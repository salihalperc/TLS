"""
demo/eval_pcap.py
Offline replay of a recorded pcap through the demo path (capture.py -> FlowTable -> CNN), once per ipt_rounding mode,
scored against the SNI reference label (docs/demo_design.md section 10 step 4 and the M3 IPT rounding task).

    venv/bin/python -m demo.eval_pcap demo/data/rehearsal.pcap [--out results/demo_ipt_rounding.json]

Per mode: flows classified (final predictions), flows with a reference label, top-1 / top-3 accuracy vs the SNI
label, share without a matching training class, share uncertain (top-1 < tau), and how many flows' CNN inputs differ
from the floor mode. It only reports; choosing a mode (config flows.ipt_rounding) and writing it into
demo/VALIDATION.md is a separate, manual step. Live numbers are a domain-shift finding, not report metrics.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np
import yaml

from demo import features
from demo.capture import Extractor, packets_from_pcap
from demo.flows import IPT_ROUNDING, FlowTable
from demo.inference import CnnPredictor
from demo.sni_map import SniMap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_CONFIG = os.path.join(ROOT, "demo", "config.yaml")


def final_flows(packets, mode: str):
    t = FlowTable.from_config(DEMO_CONFIG, ipt_rounding=mode, quiet_trigger_s=None)
    ready = []
    for p in packets:
        ready += [e.flow for e in t.add_packet(p) if e.kind == "ready"]
    ready += [e.flow for e in t.flush() if e.kind == "ready"]
    return ready


def evaluate(path: str, modes=tuple(IPT_ROUNDING)) -> dict:
    ex = Extractor()
    packets = packets_from_pcap(path, ex)
    pred, smap = CnnPredictor(), SniMap()
    with open(DEMO_CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = {"pcap": os.path.relpath(os.path.abspath(path), ROOT),
           "pcap_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
           "created": dt.datetime.now().isoformat(timespec="seconds"), "model": pred.model_tag, "tau": pred.tau,
           "n_packets_per_flow": cfg["flows"]["n_packets"], "capture_counts": dict(ex.counts), "modes": {}}
    base = None
    for mode in modes:
        flows = final_flows(packets, mode)
        recs = [f.record for f in flows]
        P = pred.predict(recs)
        X = features.cnn_input(recs) if recs else np.zeros((0, 3, 30), np.float32)
        key = [(f.meta.client, f.meta.server, f.first_payload_us) for f in flows]
        if base is None:
            base = dict(zip(key, X))
        refs = [smap.label(f.meta.reference_sni) for f in flows]
        comp = [(p, r) for p, r in zip(P, refs) if r is not None]
        n = len(flows)
        out["modes"][mode] = {
            "flows_classified": n,
            "flows_short_lt_n": sum(f.record.ppi_len < cfg["flows"]["n_packets"] for f in flows),
            "flows_without_sni": sum(f.meta.reference_sni is None for f in flows),
            "flows_without_matching_class": sum(r is None for r in refs),
            "comparable": len(comp),
            "top1_correct": sum(p.top1 == r for p, r in comp),
            "top3_correct": sum(r in [c for c, _ in p.top3] for p, r in comp),
            "top1_accuracy": (sum(p.top1 == r for p, r in comp) / len(comp)) if comp else None,
            "top3_accuracy": (sum(r in [c for c, _ in p.top3] for p, r in comp) / len(comp)) if comp else None,
            "share_without_matching_class": (sum(r is None for r in refs) / n) if n else None,
            "share_uncertain": (sum(p.uncertain for p in P) / n) if n else None,
            "cnn_inputs_differ_from_floor": sum(not np.array_equal(base.get(k), x) for k, x in zip(key, X)),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "demo_ipt_rounding.json"))
    args = ap.parse_args(argv)
    res = evaluate(args.pcap)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for m, r in res["modes"].items():
        print(f"{m:17s} flows {r['flows_classified']:5d}  comparable {r['comparable']:5d}  "
              f"top1 {r['top1_correct']}/{r['comparable']}  top3 {r['top3_correct']}/{r['comparable']}  "
              f"inputs differing from floor {r['cnn_inputs_differ_from_floor']}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
