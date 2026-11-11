"""
scripts/diagnose_flow_features.py
Distribution-level diagnostic that identified the log_byte_ratio definition: compares standardised
quantiles of candidate byte-ratio formulas on a 200,000-flow datazoo sample of W-2021-41 with the stored
X_flow column (results/processed/test_data.npz). Also compares all 11 rebuilt features (current
src/preprocess.py + artifacts/scaler.joblib) with the stored columns.
Note: this is a distribution comparison of two DIFFERENT samples of the same week; row-level parity is
checked in scripts/check_preprocessing_parity.py. Writes results/flow_feature_diagnostics.json.
"""
import os
import sys
import json
import joblib
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
from preprocess import build_flow_vector  # noqa: E402

Q = [5, 25, 50, 75, 95]


def zq(v):
    v = np.asarray(v, float)
    return [float(x) for x in np.percentile((v - v.mean()) / v.std(), Q)]


def main():
    from cesnet_datazoo.datasets import CESNET_TLS22
    from cesnet_datazoo.config import DatasetConfig, AppSelection
    ds = CESNET_TLS22(data_root="data/CESNET-TLS22", size="XS", silent=True)
    ds.set_dataset_config_and_initialize(DatasetConfig(
        dataset=ds, apps_selection=AppSelection.ALL_KNOWN, train_period_name="W-2021-40",
        test_period_name="W-2021-41", train_size=1000, test_known_size=200000, min_train_samples_per_app=500,
        need_val_set=False, train_workers=0, test_workers=0))
    df = ds.get_test_df()
    B, R = df.BYTES.values.astype(float), df.BYTES_REV.values.astype(float)
    Xo = np.load("results/processed/test_data.npz")["X_flow"]
    names = json.load(open("artifacts/feature_order.json"))
    cands = {"log1p(BYTES/(BYTES_REV+1))": np.log1p(B / (R + 1)), "log1p(BYTES_REV/(BYTES+1))": np.log1p(R / (B + 1)),
             "BYTES/(BYTES+BYTES_REV)": B / (B + R), "log1p(BYTES/(BYTES+BYTES_REV))": np.log1p(B / (B + R)),
             "log((BYTES+1)/(BYTES_REV+1))": np.log((B + 1) / (R + 1))}
    stored_q = zq(Xo[:, names.index("log_byte_ratio")])
    cand_q = {k: zq(v) for k, v in cands.items()}
    best = min(cand_q, key=lambda k: max(abs(a - b) for a, b in zip(cand_q[k], stored_q)))
    Xn, _ = build_flow_vector(df, scaler=joblib.load("artifacts/scaler.joblib"))
    out = {"quantiles": Q, "stored_log_byte_ratio_z_quantiles": stored_q, "candidate_z_quantiles": cand_q,
           "best_matching_candidate": best,
           "rebuilt_vs_stored_per_feature": {n: {"rebuilt_mean": float(Xn[:, j].mean()), "rebuilt_std": float(Xn[:, j].std()),
                                                 "stored_mean": float(Xo[:, j].mean()), "stored_std": float(Xo[:, j].std()),
                                                 "rebuilt_median": float(np.median(Xn[:, j])), "stored_median": float(np.median(Xo[:, j]))}
                                             for j, n in enumerate(names)}}
    json.dump(out, open("results/flow_feature_diagnostics.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
