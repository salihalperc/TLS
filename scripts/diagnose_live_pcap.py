"""
scripts/diagnose_live_pcap.py
Diagnosis of the CNN's live accuracy on a recorded pcap (demo M3, docs/project_report.md §9, demo/VALIDATION.md).
Inference only: no training, no change to demo/ logic. The pcap is replayed through the demo path
(demo.capture Extractor -> demo.flows FlowTable, ipt_rounding floor, no provisional predictions -> CnnPredictor) and
compared with the stored training inputs (results/processed/train_data.npz).

    venv/bin/python scripts/diagnose_live_pcap.py PCAP [--out results/demo_live_diagnosis.json] [--parts ...]

Parts (default: all; later parts reuse the flows and predictions of the same run):
  accuracy        per-flow table (SNI reference label, top-3, payload packets, ECH flag, first client / server size,
                  retransmissions / 1-byte payloads / > 1448 B sizes inside the PPI); top-1 / top-3 overall, without
                  ECH, ECH only, 30 vs < 30 payload packets; per reference label; most frequent predictions and
                  (reference -> predicted) pairs
  distributions   first client / server payload size, PPI length, direction shares: live vs stored train
                  (size channel x 1500); client SYN and server SYN-ACK MSS options; per-flow largest payload size
  cf_clienthello  COUNTERFACTUAL: first client payload size := train median, then re-predict
  cf_fullsize     COUNTERFACTUAL: live full-size sizes {1392, 1412, 1420} := 1448 or 1460, then re-predict;
                  concentration of "full size" (>= 1380 B) in the train data
  tau             comparable flows split by top-1 probability >= tau / < tau; how often the most frequent wrong
                  top-1 class is predicted for flows whose reference is another class
  category        top-1 service and reference mapped to category_name (results/processed/label_map.json)

Counterfactuals alter live inputs toward the training data and re-score the same flows: they are DIAGNOSTICS, not
evaluations. The output holds own-traffic data (SNIs): it is written to a git-ignored file and never committed.
Comparable flow = the ClientHello SNI maps to a training class (demo/sni_map.py). The script holds no traffic data.
"""
import argparse
import collections
import copy
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from demo.capture import Extractor, decode, packets_from_frames  # noqa: E402
from demo.eval_pcap import final_flows  # noqa: E402
from demo.inference import CnnPredictor  # noqa: E402
from demo.pcapio import read_frames  # noqa: E402
from demo.sni_map import SniMap  # noqa: E402

PARTS = ["accuracy", "distributions", "cf_clienthello", "cf_fullsize", "tau", "category"]
MODE = "floor"
LIVE_FULL_SIZES = (1392, 1412, 1420)     # full-size segments seen live (MSS clamped by the servers)
REMAP_TARGETS = (1448, 1460)
FULL_SIZE_MIN = 1380
TRAIN_FULL_VALUES = (1460, 1448, 1380)
MSS_LIMIT = 1448                         # sizes above this cannot be one Ethernet/Wi-Fi segment with TCP timestamps


class EchExtractor(Extractor):
    """Extractor that also records which client 4-tuples sent a ClientHello with the ECH extension."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.ech_keys = set()

    def feed(self, fr):
        before = self.counts["ech"]
        r = super().feed(fr)
        if r is not None and self.counts["ech"] > before:
            p = r[0]
            self.ech_keys.add(((p.src, p.sport), (p.dst, p.dport)))
        return r


def acc(xs):
    n = len(xs)
    t1 = sum(x["top1_correct"] for x in xs)
    t3 = sum(x["top3_correct"] for x in xs)
    return {"n": n, "top1": t1, "top3": t3, "top1_acc": round(t1 / n, 4) if n else None,
            "top3_acc": round(t3 / n, 4) if n else None}


def q(a):
    a = np.asarray(a, dtype=float)
    return {"n": int(a.size), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "mean": round(float(a.mean()), 4)}


def first_dir(rec, d):
    return next((s for s, x in zip(rec.sizes, rec.directions) if x == d), None)


def tcp_mss(fr, h):
    """MSS option of a SYN / SYN-ACK (TCP options sit between the fixed TCP header and the payload)."""
    d = fr.data
    for tcp in range(h.payload_off - 60, h.payload_off - 19):          # locate the TCP header by its ports
        if tcp < 0 or int.from_bytes(d[tcp:tcp + 2], "big") != h.sport or \
                int.from_bytes(d[tcp + 2:tcp + 4], "big") != h.dport or tcp + (d[tcp + 12] >> 4) * 4 != h.payload_off:
            continue
        i = tcp + 20
        while i < h.payload_off:
            k = d[i]
            if k == 0:
                break
            if k == 1:
                i += 1
                continue
            if i + 1 >= h.payload_off or d[i + 1] < 2:
                break
            if k == 2 and d[i + 1] == 4:
                return int.from_bytes(d[i + 2:i + 4], "big")
            i += d[i + 1]
        return None
    return None


def train_stats():
    X = np.load("results/processed/train_data.npz")["X_ppi"]
    dirs = X[:, 1, :]
    sizes = np.rint(X[:, 2, :] * 1500).astype(np.int64)
    return dirs, sizes


def first_of(dirs, sizes, d):
    m = dirs == d
    has = m.any(1)
    return sizes[np.arange(len(sizes)), m.argmax(1)][has], int((~has).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap")
    ap.add_argument("--out", default="results/demo_live_diagnosis.json")
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    args = ap.parse_args(argv)
    parts = set(args.parts)

    # ---------------- replay (shared by all parts) ----------------
    ex = EchExtractor()
    with open(args.pcap, "rb") as f:
        frames = list(read_frames(f))
    packets = list(packets_from_frames(frames, ex))
    segs = collections.defaultdict(list)            # directed 4-tuple -> [(ts_us, seq, payload_len)]
    syn_mss, synack_mss = collections.Counter(), collections.Counter()
    for fr in frames:
        h = decode(fr)
        if h is None:
            continue
        segs[(h.src, h.sport, h.dst, h.dport)].append((fr.ts_us, h.seq, h.payload_len))
        if h.syn:
            (synack_mss if h.ack else syn_mss)[tcp_mss(fr, h)] += 1
    flows = final_flows(packets, MODE)
    pred, smap = CnnPredictor(), SniMap()
    P = pred.predict([f.record for f in flows])

    def ppi_anomalies(f):
        """In the flow's PPI: retransmissions (payload seq not above the previous payload seq of that direction:
        the dataset's 'non-increasing SEQ' rule), 1-byte payloads, sizes > MSS_LIMIT (coalesced TSO/LRO frames)."""
        c, s = f.meta.client, f.meta.server
        up = [(t, q_, n, 1) for t, q_, n in segs[(c[0], c[1], s[0], s[1])] if t >= f.first_payload_us and n > 0]
        down = [(t, q_, n, -1) for t, q_, n in segs[(s[0], s[1], c[0], c[1])] if t >= f.first_payload_us and n > 0]
        last, retx = {}, 0
        for _t, sq, _n, d in sorted(up + down)[:f.record.ppi_len]:
            if d in last and (((sq - last[d]) & 0xFFFFFFFF) >= 0x80000000 or sq == last[d]):
                retx += 1
            else:
                last[d] = sq
        return {"retransmissions_in_ppi": retx,
                "one_byte_payloads_in_ppi": sum(1 for x in f.record.sizes if x == 1),
                "sizes_gt_1448_in_ppi": sum(1 for x in f.record.sizes if x > MSS_LIMIT)}

    rows = []
    for f, p in zip(flows, P):
        ref = smap.label(f.meta.reference_sni)
        r = f.record
        rows.append({
            "sni": f.meta.reference_sni, "reference_label": ref,
            "ech": (f.meta.client, f.meta.server) in ex.ech_keys,
            "top3": [[n, round(pr, 4)] for n, pr in p.top3],
            "top1_correct": ref is not None and p.top1 == ref,
            "top3_correct": ref is not None and ref in [n for n, _ in p.top3],
            "n_payload_packets": r.ppi_len, "end_reason": f.meta.end_reason,
            "first_client_size": first_dir(r, 1), "first_server_size": first_dir(r, -1),
            "first_packet_dir": r.directions[0] if r.directions else None,
            **ppi_anomalies(f)})
    ci = [i for i, x in enumerate(rows) if x["reference_label"] is not None]
    comp = [rows[i] for i in ci]

    out = {"pcap": os.path.relpath(os.path.abspath(args.pcap), ROOT),
           "pcap_sha256": hashlib.sha256(open(args.pcap, "rb").read()).hexdigest(),
           "created": dt.datetime.now().isoformat(timespec="seconds"),
           "script": "scripts/diagnose_live_pcap.py", "parts": sorted(parts), "mode": MODE, "model": pred.model_tag,
           "tau": pred.tau, "capture_counts": dict(ex.counts), "flows_classified": len(rows), "comparable": len(comp)}

    if "accuracy" in parts:
        out["accuracy"] = {"all_comparable": acc(comp), "non_ech": acc([x for x in comp if not x["ech"]]),
                           "ech_only": acc([x for x in comp if x["ech"]]),
                           "ppi_len_30": acc([x for x in comp if x["n_payload_packets"] == 30]),
                           "ppi_len_lt_30": acc([x for x in comp if x["n_payload_packets"] < 30])}
        out["ech_flows_total"] = sum(x["ech"] for x in rows)
        out["ech_flows_comparable"] = sum(x["ech"] for x in comp)
        out["ech_sni_counts"] = collections.Counter(x["sni"] for x in rows if x["ech"]).most_common()
        lab = collections.Counter(x["reference_label"] for x in comp)
        out["per_reference_label"] = [{"label": l, **acc([x for x in comp if x["reference_label"] == l])}
                                      for l, _ in lab.most_common()]
        out["predicted_top1_all_flows"] = collections.Counter(x["top3"][0][0] for x in rows).most_common(15)
        out["predicted_top1_comparable"] = collections.Counter(x["top3"][0][0] for x in comp).most_common(15)
        out["ref_to_pred_pairs"] = [[f"{a} -> {b}", n] for (a, b), n in collections.Counter(
            (x["reference_label"], x["top3"][0][0]) for x in comp if not x["top1_correct"]).most_common(15)]
        out["flows_with_size_gt_1448"] = sum(x["sizes_gt_1448_in_ppi"] > 0 for x in rows)
        out["ppi_anomalies_comparable"] = {
            k: {"flows_with_any": sum(x[k] > 0 for x in comp), "total_packets": sum(x[k] for x in comp)}
            for k in ("retransmissions_in_ppi", "one_byte_payloads_in_ppi", "sizes_gt_1448_in_ppi")}
        out["per_flow"] = rows

    need_train = parts & {"distributions", "cf_clienthello", "cf_fullsize"}
    if need_train:
        dtr, str_ = train_stats()
        tr_fc, tr_fc_missing = first_of(dtr, str_, 1)
    if "distributions" in parts:
        tr_fs, tr_fs_missing = first_of(dtr, str_, -1)
        tr_len = (dtr != 0).sum(1)
        tr_plus = (dtr == 1).sum(1) / np.maximum(tr_len, 1)
        dist = {"train": {"first_client_size": q(tr_fc), "first_server_size": q(tr_fs), "ppi_len": q(tr_len),
                          "frac_plus1": q(tr_plus), "frac_minus1": q(1 - tr_plus),
                          "first_packet_is_client": round(float((dtr[:, 0] == 1).mean()), 4),
                          "second_packet_is_client": round(float((dtr[:, 1] == 1).mean()), 4),
                          "share_first_client_size_gt_1500": round(float((tr_fc > 1500).mean()), 4),
                          "share_ppi_len_30": round(float((tr_len == 30).mean()), 4),
                          "flows_without_client_packet": tr_fc_missing,
                          "flows_without_server_packet": tr_fs_missing}}
        for name, idx in (("all_classified", range(len(rows))), ("comparable", ci)):
            xs = [rows[i] for i in idx]
            recs = [flows[i].record for i in idx]
            plus = [sum(d == 1 for d in r.directions) / r.ppi_len for r in recs]
            dist["live_" + name] = {
                "first_client_size": q([x["first_client_size"] for x in xs if x["first_client_size"] is not None]),
                "first_server_size": q([x["first_server_size"] for x in xs if x["first_server_size"] is not None]),
                "ppi_len": q([x["n_payload_packets"] for x in xs]),
                "frac_plus1": q(plus), "frac_minus1": q([1 - v for v in plus]),
                "first_packet_is_client": round(float(np.mean([x["first_packet_dir"] == 1 for x in xs])), 4),
                "second_packet_is_client": round(float(np.mean([r.directions[1] == 1 for r in recs if r.ppi_len > 1])), 4),
                "share_first_client_size_gt_1500": round(float(np.mean([(x["first_client_size"] or 0) > 1500 for x in xs])), 4),
                "share_ppi_len_30": round(float(np.mean([x["n_payload_packets"] == 30 for x in xs])), 4)}
        out["distributions"] = dist
        med = int(np.median(tr_fc))
        fcs = [x["first_client_size"] for x in rows]
        out["first_client_size_live"] = {
            "train_median": med, "flows": len(rows), "equal_train_median": sum(s == med for s in fcs),
            "gt_1000": sum((s or 0) > 1000 for s in fcs),
            "gt_1000_with_ech": sum((x["first_client_size"] or 0) > 1000 and x["ech"] for x in rows),
            "most_common": collections.Counter(fcs).most_common(10)}
        all_sizes = [s for f in flows for s in f.record.sizes]
        out["live_sizes"] = {
            "ppi_packets": len(all_sizes), "max": max(all_sizes),
            "share_ge_1380": round(float(np.mean([s >= FULL_SIZE_MIN for s in all_sizes])), 4),
            "per_flow_max_counts": collections.Counter(max(f.record.sizes) for f in flows).most_common(10),
            "ipv6_flows": sum(":" in f.meta.server[0] for f in flows)}
        out["syn_mss"] = {"client_syn": syn_mss.most_common(), "server_syn_ack": synack_mss.most_common(),
                          "server_syn_ack_min": min(k for k in synack_mss if k is not None),
                          "server_syn_ack_max": max(k for k in synack_mss if k is not None)}

    if "cf_clienthello" in parts:
        med = int(np.median(tr_fc))
        recs = []
        for i in ci:
            r = copy.deepcopy(flows[i].record)
            j = next((k for k, d in enumerate(r.directions) if d == 1), None)
            if j is not None:
                r.sizes[j] = med
            recs.append(r)
        cf = [{"top1_correct": p.top1 == x["reference_label"],
               "top3_correct": x["reference_label"] in [n for n, _ in p.top3],
               "ech": x["ech"], "top1_changed": p.top1 != x["top3"][0][0]}
              for x, p in zip(comp, pred.predict(recs))]
        out["counterfactual_first_client_size"] = {
            "NOTE": "DIAGNOSTIC ONLY, not a valid evaluation: the first client payload size of every comparable live "
                    "flow is overwritten with the stored-train median before inference.",
            "train_median_first_client_size": med,
            "all_comparable": acc(cf), "non_ech": acc([c for c in cf if not c["ech"]]),
            "top1_changed": sum(c["top1_changed"] for c in cf)}

    if "cf_fullsize" in parts:
        def score(target):
            recs, n_pk = [], 0
            for i in ci:
                r = copy.deepcopy(flows[i].record)
                if target is not None:
                    for k, s in enumerate(r.sizes):
                        if s in LIVE_FULL_SIZES:
                            r.sizes[k] = target
                            n_pk += 1
                recs.append(r)
            Pc = pred.predict(recs)
            res = {}
            for name, sel in [("all", None)] + [(l, l) for l in ("youtube", "twitch", "microsoft-authentication")]:
                idx = [k for k, x in enumerate(comp) if sel is None or x["reference_label"] == sel]
                t1 = sum(Pc[k].top1 == comp[k]["reference_label"] for k in idx)
                t3 = sum(comp[k]["reference_label"] in [n for n, _ in Pc[k].top3] for k in idx)
                res[name] = {"n": len(idx), "top1": t1, "top3": t3, "top1_acc": round(t1 / len(idx), 4) if idx else None,
                             "top3_acc": round(t3 / len(idx), 4) if idx else None}
            res["packets_remapped"] = n_pk
            res["flows_with_remapped_packet"] = sum(any(s in LIVE_FULL_SIZES for s in flows[i].record.sizes) for i in ci)
            res["predicted_top1_most_common"] = collections.Counter(p.top1 for p in Pc).most_common(8)
            return res, [p.top1 for p in Pc]

        base, base_top1 = score(None)
        sizes_txt = "{" + ", ".join(map(str, LIVE_FULL_SIZES)) + "}"
        block = {"NOTE": f"DIAGNOSTIC ONLY, not a valid evaluation: every live payload size in {sizes_txt} "
                         f"is overwritten before inference ({MODE} mode, comparable flows).",
                 "live_full_sizes": list(LIVE_FULL_SIZES), "baseline": base}
        for t in REMAP_TARGETS:
            r, top1 = score(t)
            r["top1_changed_vs_baseline"] = sum(a != b for a, b in zip(base_top1, top1))
            block[f"to_{t}"] = r
        s = np.where(dtr != 0, str_, 0)
        mx = s.max(1)
        sel = mx >= FULL_SIZE_MIN
        full = s[sel][s[sel] >= FULL_SIZE_MIN]
        cnt = collections.Counter(full.tolist())
        tot = full.size
        block["train_full_size_concentration"] = {
            "flows_total": int(len(s)), "flows_max_ge_1380": int(sel.sum()),
            "full_size_def": "packets with size >= 1380 in flows whose largest packet is >= 1380",
            "full_size_packets": int(tot),
            "share_exactly": {str(v): round(cnt[v] / tot, 4) for v in TRAIN_FULL_VALUES},
            "share_1460_1448_1380_combined": round(sum(cnt[v] for v in TRAIN_FULL_VALUES) / tot, 4),
            "share_in_live_values_1392_1412_1420": round(sum(cnt[v] for v in LIVE_FULL_SIZES) / tot, 4),
            "top_full_size_values": [[k, round(v / tot, 4)] for k, v in cnt.most_common(8)],
            "per_flow_max_share_exactly": {str(v): round(float((mx[sel] == v).mean()), 4) for v in TRAIN_FULL_VALUES},
            "per_flow_max_share_combined": round(float(np.isin(mx[sel], TRAIN_FULL_VALUES).mean()), 4)}
        out["counterfactual_fullsize_remap"] = block

    if "tau" in parts:
        top1 = lambda x: x["top3"][0]
        hi = [x for x in comp if top1(x)[1] >= pred.tau]
        lo = [x for x in comp if top1(x)[1] < pred.tau]
        wrong = collections.Counter(top1(x)[0] for x in comp if not x["top1_correct"])
        cls = wrong.most_common(1)[0][0] if wrong else None
        other = [x for x in comp if x["reference_label"] != cls]
        hit = [x for x in other if top1(x)[0] == cls]
        out["tau_split_and_grammarly"] = {
            "source": "per-flow predictions of this run", "tau": pred.tau,
            "top1_prob_ge_tau": acc(hi), "top1_prob_lt_tau": acc(lo),
            "most_frequent_wrong_top1_class": cls,
            "grammarly": {
                "comparable_with_reference_not_grammarly": sum(x["reference_label"] != "grammarly" for x in comp),
                "predicted_grammarly_top1": sum(top1(x)[0] == "grammarly" and x["reference_label"] != "grammarly"
                                                for x in comp),
                "comparable_with_reference_grammarly": sum(x["reference_label"] == "grammarly" for x in comp),
                "predicted_grammarly_top1_all_flows": sum(top1(x)[0] == "grammarly" for x in rows),
                "grammarly_top1_prob_median": float(np.median(
                    [top1(x)[1] for x in comp if top1(x)[0] == "grammarly" and x["reference_label"] != "grammarly"]
                    or [np.nan]))},
            "most_frequent_wrong_top1": {"class": cls, "comparable_with_other_reference": len(other),
                                         "predicted": len(hit), "share": round(len(hit) / len(other), 4) if other else None,
                                         "top1_prob_median": float(np.median([top1(x)[1] for x in hit])) if hit else None}}
        g = out["tau_split_and_grammarly"]["grammarly"]
        g["share"] = round(g["predicted_grammarly_top1"] / g["comparable_with_reference_not_grammarly"], 4)

    if "category" in parts:
        lm = json.load(open("results/processed/label_map.json"))
        cat = {v["service_name"]: v["category_name"] for v in lm.values()}
        ok = [cat[x["top3"][0][0]] == cat[x["reference_label"]] for x in comp]
        noech = [o for o, x in zip(ok, comp) if not x["ech"]]
        out["category_level"] = {
            "source": "top-1 and reference label of this run, mapped service -> category_name via "
                      "results/processed/label_map.json",
            "note": "service-trained CNN evaluated at category level; not a model trained on categories",
            "n": len(comp), "top1_category_correct": sum(ok),
            "top1_category_accuracy": round(sum(ok) / len(comp), 4) if comp else None,
            "top1_service_correct": sum(x["top1_correct"] for x in comp),
            "non_ech": {"n": len(noech), "top1_category_correct": sum(noech),
                        "top1_category_accuracy": round(sum(noech) / len(noech), 4) if noech else None},
            "n_reference_categories": len({cat[x["reference_label"]] for x in comp})}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    a = out.get("accuracy", {}).get("all_comparable")
    print(f"flows {len(rows)}, comparable {len(comp)}" + (f", top-1 {a['top1']}, top-3 {a['top3']}" if a else "")
          + f" -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
