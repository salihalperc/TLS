"""demo/tests/test_dataset_parity.py: DatasetSource + FlowTable + features against the offline parity fixture
(results/fixtures/parity_500.npz) and the stored model inputs (results/processed/test_data.npz).
Run: venv/bin/python demo/tests/test_dataset_parity.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _runner import ROOT, need, run  # noqa: E402
from demo import features  # noqa: E402
from demo.flows import FlowTable  # noqa: E402
from demo.sources import DatasetSource  # noqa: E402
from preprocess import build_cnn_tensor  # noqa: E402  (src/ on path via demo.features)

TOL = 1e-6
_cache = {}


def src():
    if "src" not in _cache:
        _cache["src"] = DatasetSource()
        _cache["stored"] = np.load(os.path.join(ROOT, "results/processed/test_data.npz"))
    return _cache["src"]


def stored(key):
    src()
    return _cache["stored"][key][_cache["src"].stored_test_index]


def assemble(ack_in_gaps=True, **overrides):
    """Packet stream -> FlowTable (demo/config.yaml + overrides) -> {fixture row: FlowRecord} for ready flows."""
    s = src()
    t = FlowTable.from_config(os.path.join(ROOT, "demo", "config.yaml"), **overrides)
    ready = {}
    for p in s.packets(ack_in_gaps=ack_in_gaps):
        for e in t.add_packet(p):
            if e.kind == "ready":
                i = s.index_of_client(e.flow.meta.client)
                assert i not in ready, "flow classified twice"
                ready[i] = e.flow.record
    for e in t.flush():
        if e.kind == "ready":
            ready[s.index_of_client(e.flow.meta.client)] = e.flow.record
    return ready


def test_records_cnn_input_equals_stored_tensor():
    s = src()
    X = features.cnn_input([r for _, r in s.records()])
    assert np.array_equal(X, build_cnn_tensor(list(s.raw_ppi)))
    d = float(np.abs(X - stored("X_ppi")).max())
    print(f"    records(): n={len(X)}, max |cnn_input - stored X_ppi| = {d:.3g}")
    assert d < TOL


def test_records_rf_input_equals_stored_flow_vector():
    s = src()
    X = features.rf_input([r for _, r in s.records()])
    d = float(np.abs(X - stored("X_flow")).max())
    print(f"    records(): max |rf_input - stored X_flow| = {d:.3g}  (features: {len(features.FEATURE_ORDER)})")
    assert d < 1e-5


def test_ppi_duration_and_roundtrip_rules_match_dataset():
    s = src()
    recs = [r for _, r in s.records()]
    for r in recs:
        r.ppi_duration_s = r.ppi_roundtrips = None   # force the live (derived) rules
    dur = np.array([r.get_ppi_duration_s() for r in recs])
    rt = np.array([r.get_ppi_roundtrips() for r in recs])
    dd = float(np.abs(dur - s.stats["PPI_DURATION"]).max())
    rt_ok = float((rt == s.stats["PPI_ROUNDTRIPS"]).mean())
    print(f"    derived PPI_DURATION max abs diff {dd:.3g} s; derived PPI_ROUNDTRIPS agreement {rt_ok:.4f} (n={len(recs)})")
    assert dd < 1e-3 and rt_ok == 1.0


def test_configured_idle_timeout_splits_no_stored_flow():
    """No stored train/val/test flow has an in-PPI gap >= the configured idle timeout (design said 30 s; it would
    split flows). Test split recomputed here from the stored tensors; train/val from results/demo_ppi_facts.json."""
    import json
    t_cfg = FlowTable.from_config(os.path.join(ROOT, "demo", "config.yaml")).idle_timeout_s
    Xp = _cache["stored"]["X_ppi"] if "stored" in _cache else np.load(os.path.join(ROOT, "results/processed/test_data.npz"))["X_ppi"]
    real = Xp[:, 1, :] != 0
    max_test_ms = float(np.rint(np.expm1(Xp[:, 0, :].astype(np.float64)))[real].max())
    facts = json.load(open(os.path.join(ROOT, "results/demo_ppi_facts.json")))
    assert facts["test"]["max_ipt_ms"] == max_test_ms
    print(f"    idle_timeout={t_cfg} s; max in-PPI gap: test {max_test_ms:.0f} ms (n={len(Xp)}), "
          f"train {facts['train']['max_ipt_ms']:.0f} ms, val {facts['val']['max_ipt_ms']:.0f} ms")
    assert t_cfg * 1000 > facts["max_ipt_ms_all_splits"] >= max_test_ms


def test_configured_active_timeout_splits_no_stored_flow():
    """No stored flow's PPI span (first to last payload packet) reaches the configured active timeout (a flow ends
    when its duration >= active_timeout_s). Test split recomputed here; all splits from results/demo_ppi_facts.json."""
    import json
    t_act = FlowTable.from_config(os.path.join(ROOT, "demo", "config.yaml")).active_timeout_s
    Xp = _cache["stored"]["X_ppi"] if "stored" in _cache else np.load(os.path.join(ROOT, "results/processed/test_data.npz"))["X_ppi"]
    real = Xp[:, 1, :] != 0
    max_test_span_ms = float((np.rint(np.expm1(Xp[:, 0, :].astype(np.float64))) * real).sum(1).max())
    facts = json.load(open(os.path.join(ROOT, "results/demo_ppi_facts.json")))
    assert facts["test"]["max_ppi_span_ms"] == max_test_span_ms
    print(f"    active_timeout={t_act} s; max PPI span: test {max_test_span_ms:.0f} ms, "
          f"all splits {facts['max_ppi_span_ms_all_splits']:.0f} ms")
    assert t_act * 1000 > facts["max_ppi_span_ms_all_splits"] >= max_test_span_ms


def test_roundtrip_rule_on_all_stored_test_flows():
    """PPI_ROUNDTRIPS recovered from stored X_flow (inverse of the exact scaler) == rule on the stored directions."""
    import joblib
    d = src() and _cache["stored"]
    sc = joblib.load(os.path.join(ROOT, "artifacts/scaler.joblib"))
    col = features.FEATURE_ORDER.index("log_PPI_ROUNDTRIPS")
    rt_flow = np.rint(np.expm1(d["X_flow"][:, col].astype(np.float64) * sc.scale_[col] + sc.mean_[col]))
    dirs = d["X_ppi"][:, 1, :]
    rt_rule = ((dirs[:, :-1] == 1) & (dirs[:, 1:] == -1)).sum(1)
    share = float((rt_flow == rt_rule).mean())
    print(f"    roundtrip rule match on stored test flows: {share:.6f} (n={len(rt_rule)})")
    assert share == 1.0


def test_packet_path_reproduces_stored_tensor_all_ipt_modes():
    """Full assembler path with the configured settings; every ipt_rounding mode gives identical tensors here
    because the synthetic timestamps sit on whole ms (the modes differ only for live, sub-ms timestamps)."""
    s = src()
    for mode in ("floor", "round", "floor_timestamps"):
        ready = assemble(ipt_rounding=mode)
        assert sorted(ready) == list(range(len(s))), f"{len(s) - len(ready)} flows not classified"
        X = features.cnn_input([ready[i] for i in range(len(s))])
        d = float(np.abs(X - stored("X_ppi")).max())
        print(f"    packets() ipt_rounding={mode}: {len(ready)}/{len(s)} ready, max diff {d:.3g}")
        assert d < TOL
    _cache["X_packet_path"] = X


def test_cnn_on_packet_path_matches_saved_predictions():
    if "X_packet_path" not in _cache:
        test_packet_path_reproduces_stored_tensor_all_ipt_modes()
    from models import PacketCNN1D
    ck = torch.load(os.path.join(ROOT, "models/cnn.pt"), map_location="cpu")
    net = PacketCNN1D(ck["config"]["in_channels"], ck["config"]["num_classes"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(_cache["X_packet_path"])).argmax(1).numpy()
    need(os.path.join(ROOT, f"results/predictions/{ck['config']['tag']}_preds.npz"))
    saved = np.load(os.path.join(ROOT, f"results/predictions/{ck['config']['tag']}_preds.npz"))
    idx = src().stored_test_index
    agree = float((pred == saved["y_test_pred"][idx]).mean())
    acc = float((pred == src().y).mean())
    print(f"    CNN ({ck['config']['tag']}) on packet-path tensors: agreement with saved preds {agree:.4f}, "
          f"accuracy vs true label {acc:.4f} (n={len(pred)}, fixture rows only)")
    assert agree == 1.0


if __name__ == "__main__":
    sys.exit(run(dict(globals())))
