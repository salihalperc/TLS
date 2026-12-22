"""demo/tests/test_pipeline.py: DATASET mode end to end with a simulated clock (packets -> FlowTable -> CNN ->
messages): final predictions equal the saved test predictions, provisional predictions for quiet short flows,
stats arithmetic, flow detail. Run: venv/bin/python demo/tests/test_pipeline.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import ROOT, need, run  # noqa: E402
from demo.flows import FlowTable  # noqa: E402
from demo.inference import CnnPredictor  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402
from demo.sources import DatasetSource, load_label_map  # noqa: E402

CFG = os.path.join(ROOT, "demo", "config.yaml")
_c = {}


def replay(kind="fixture", limit=None, start=1_762_500_000.0, interval=0.5, tick=0.1, **table_kw):
    """Runs the whole source; start is epoch-sized (as in the server) to check that timestamps do not drift."""
    s = DatasetSource(kind=kind, limit=limit)
    if "pred" not in _c:
        _c["pred"] = CnnPredictor()
    pl = Pipeline(s, _c["pred"], FlowTable.from_config(CFG, **table_kw), s.stream(start=start, interval_s=interval))
    msgs, now = [], start - 1.0
    while not pl.exhausted:
        now += tick
        msgs += pl.advance(now)
    return s, pl, msgs


def test_dataset_replay_final_predictions_equal_saved():
    s, pl, msgs = replay()
    finals = {}
    for m in msgs:
        if m["cnn"] and m["cnn"]["final"]:
            finals[m["flow_id"]] = m
    assert len(finals) == len(s), f"{len(finals)} final predictions for {len(s)} flows"
    lm = load_label_map()
    need(os.path.join(ROOT, f"results/predictions/{_c['pred'].model_tag}_preds.npz"))
    saved = np.load(os.path.join(ROOT, f"results/predictions/{_c['pred'].model_tag}_preds.npz"))["y_test_pred"]
    by_ref = {}
    for fid, f in pl.flows.items():
        by_ref[fid] = s.index_of_client(f.meta.client)
    agree = np.mean([m["cnn"]["top3"][0][0] == lm[str(saved[s.stored_test_index[by_ref[fid]]])]["service_name"]
                     for fid, m in finals.items()])
    st = pl.stats()
    print(f"    fixture replay: {len(finals)} final predictions, agreement with saved preds {agree:.4f}; "
          f"provisional predictions {st['provisional_predictions']}; running accuracy "
          f"{st['matched']}/{st['comparable']} (fixture rows only, not a report number)")
    assert agree == 1.0
    assert st["flows_classified"] == st["comparable"] == len(s)
    assert st["matched"] == sum(m["match"] for m in finals.values())
    assert sum(st["category_counts"].values()) <= len(s)
    _c["run"] = (s, pl, msgs)


def test_provisional_predictions_for_quiet_short_flows():
    s, pl, msgs = _c.get("run") or replay()
    prov = [m for m in msgs if m["cnn"] and not m["cnn"]["final"]]
    assert prov, "no provisional predictions in the fixture replay"
    for m in prov:
        assert m["state"] == "provisional" and m["cnn"]["n_payload_packets"] < 30
    # every flow that got a provisional prediction ends with a final one
    finals = {m["flow_id"] for m in msgs if m["cnn"] and m["cnn"]["final"]}
    assert {m["flow_id"] for m in prov} <= finals
    # With a pure ACK half-way through every gap (ack_in_gaps), a flow is silent for >= q s only inside a PPI gap
    # of >= 2q s, and every such gap lies before packet 30 (gap k precedes payload packet k+1, k <= 29).
    # Flows shorter than 30 end with FIN right after their last packet, so they get no quiet period at the end.
    q = pl.table.quiet_trigger_s
    gaps = [s.raw_ppi[i, 0, 1:s.ppi_length(i)] for i in range(len(s))]
    strict = {i for i, g in enumerate(gaps) if (g > 2000 * q).any()}
    border = {i for i, g in enumerate(gaps) if (g == 2000 * q).any()} - strict   # tick timing decides these
    got = {s.index_of_client(pl.flows[m["flow_id"]].meta.client) for m in prov}
    print(f"    flows with a provisional prediction: {len(got)}; with an in-PPI gap > {2 * q:.0f} s: {len(strict)} "
          f"(+{len(border)} exactly {2 * q:.0f} s)")
    assert strict <= got <= strict | border


def test_batch_latency_per_flow_and_running_mean():
    """cnn.latency_ms / batch_size of a message = the batch the flow was predicted in; mean_latency_ms = mean over
    batches, each counted once whatever its size (known batch times from a stand-in predictor)."""
    real = _c.get("pred") or CnnPredictor()

    class Timed:
        batches = []

        def predict(self, records):
            out = real.predict(records)
            if out:
                self.batches.append(len(out))
                for p in out:
                    p.latency_ms = 10.0 * len(self.batches)
            return out

    s = DatasetSource(kind="fixture", limit=20)
    pl = Pipeline(s, Timed(), FlowTable.from_config(CFG), s.stream(start=1_762_500_000.0, interval_s=0.01))
    assert pl.stats()["mean_latency_ms"] is None and pl.stats()["latency_batches"] == 0
    now = 1_762_500_000.0 - 1.0
    while not pl.exhausted:
        now += 1.0
        for m in pl.advance(now):
            if m["cnn"]:
                k = round(m["cnn"]["latency_ms"] / 10.0)
                assert m["cnn"]["batch_size"] == Timed.batches[k - 1]
    n = Timed.batches
    per_batch = np.mean([10.0 * (i + 1) for i in range(len(n))])
    per_flow = np.average([10.0 * (i + 1) for i in range(len(n))], weights=n)
    st = pl.stats()
    assert abs(per_batch - per_flow) > 1e-6, "batch sizes do not tell the two means apart"
    assert st["latency_batches"] == len(n) and sum(n) == st["flows_classified"] + st["provisional_predictions"]
    assert abs(st["mean_latency_ms"] - per_batch) < 1e-9


def test_flow_detail_and_messages_never_carry_model_inputs_beyond_ppi():
    s, pl, msgs = _c.get("run") or replay()
    fid = next(iter(pl.flows))
    d = pl.flow_detail(fid)
    assert set(d["ppi"]) == {"ipt_ms", "directions", "sizes"} and len(d["ppi"]["sizes"]) == d["n_payload_packets"]
    assert pl.flow_detail("nope") is None
    m = msgs[-1]
    assert {"type", "flow_id", "first_seen", "server", "reference_sni", "reference_label", "n_payload_packets",
            "state", "cnn", "match"} <= set(m) and "rf" not in m
    assert {m["server"] for m in msgs} == {"n/a (dataset)"} == {d["server"]}     # synthetic address never shown


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
