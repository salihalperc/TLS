"""
scripts/check_demo_ppi_facts.py
Facts about the stored model inputs that the live demo's flow assembler must match (docs/demo_design.md).
Reads results/processed/{train,val,test}_data.npz and artifacts/scaler.joblib; writes results/demo_ppi_facts.json.

1. Max in-PPI inter-packet gap (ms) per split  -> lower bound for the demo idle timeout; max PPI span (first to last
   payload packet, ms) per split -> lower bound for the demo active timeout.
2. PPI_ROUNDTRIPS rule (count of +1 directly followed by -1 in the direction channel) vs PPI_ROUNDTRIPS recovered
   from X_flow by inverting the scaler (column log_PPI_ROUNDTRIPS), per split.
3. IPT resolution: does every stored ipt value equal float32(log1p(k)) for an integer k (ms)? Share of exact zeros
   among non-first real packets.
Run: venv/bin/python scripts/check_demo_ppi_facts.py
"""
import json
import os

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
FEATURES = json.load(open("artifacts/feature_order.json"))
RT_COL = FEATURES.index("log_PPI_ROUNDTRIPS")
LEN_COL = FEATURES.index("log_PPI_LEN")


def split_facts(path, scaler):
    d = np.load(path)
    Xp, Xf = d["X_ppi"], d["X_flow"]
    ipt, dirs = Xp[:, 0, :], Xp[:, 1, :]
    real = dirs != 0
    L = real.sum(1)
    out = {"n_flows": int(len(Xp))}

    # padding sanity: real packets are a prefix
    out["real_packets_are_prefix"] = bool((real == (np.arange(Xp.shape[2])[None, :] < L[:, None])).all())

    # 1. gaps
    ms = np.expm1(ipt.astype(np.float64))
    k = np.rint(ms)
    out["max_ipt_ms"] = float(k[real].max())
    out["first_packet_ipt_all_zero"] = bool((ipt[:, 0][L > 0] == 0).all())
    for thr in (30_000, 60_000):
        out[f"flows_with_gap_gt_{thr}ms"] = int((k * real > thr).any(1).sum())
    # PPI span = time from the first to the last payload packet = sum of the in-PPI gaps (first ipt is 0)
    span = (k * real).sum(1)
    out["max_ppi_span_ms"] = float(span.max())
    out["flows_with_ppi_span_gt_300000ms"] = int((span > 300_000).sum())

    # 3. integer-ms resolution
    exact = np.log1p(k.astype(np.float32)) == ipt          # same float32 op as src/preprocess.build_cnn_tensor
    out["ipt_equals_float32_log1p_integer_share"] = float(exact[real].mean())
    out["ipt_max_abs_dist_to_integer_ms"] = float(np.abs(ms - k)[real].max())
    non_first = real.copy(); non_first[:, 0] = False
    out["non_first_real_packets"] = int(non_first.sum())
    out["non_first_ipt_exact_zero_share"] = float((ipt[non_first] == 0).mean())
    out["non_first_ipt_eq_1ms_share"] = float((k[non_first] == 1).mean())
    out["non_first_ipt_eq_2ms_share"] = float((k[non_first] == 2).mean())

    # 2. roundtrips
    U = Xf.astype(np.float64) * scaler.scale_ + scaler.mean_            # inverse StandardScaler
    rt_flow = np.expm1(U[:, RT_COL]); len_flow = np.expm1(U[:, LEN_COL])
    rt_rule = ((dirs[:, :-1] == 1) & (dirs[:, 1:] == -1)).sum(1)
    out["recovered_ppi_roundtrips_max_dist_to_integer"] = float(np.abs(rt_flow - np.rint(rt_flow)).max())
    out["roundtrip_rule_match_share"] = float((np.rint(rt_flow) == rt_rule).mean())
    out["roundtrip_rule_mismatches"] = int((np.rint(rt_flow) != rt_rule).sum())
    out["ppi_len_flow_vs_tensor_match_share"] = float((np.rint(len_flow) == L).mean())
    return out


def main():
    scaler = joblib.load("artifacts/scaler.joblib")
    res = {s: split_facts(f"results/processed/{s}_data.npz", scaler) for s in ("train", "val", "test")}
    res["max_ipt_ms_all_splits"] = max(res[s]["max_ipt_ms"] for s in ("train", "val", "test"))
    res["max_ppi_span_ms_all_splits"] = max(res[s]["max_ppi_span_ms"] for s in ("train", "val", "test"))
    json.dump(res, open("results/demo_ppi_facts.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
