"""
scripts/refit_scaler.py
FALLBACK scaler: fits a StandardScaler on the 11 UNSCALED flow features of a comparable train sample.
The artifact actually used (artifacts/scaler.joblib) is the EXACT original scaler recovered by
scripts/check_preprocessing_parity.py; this script writes results/scaler_refit_dz_sample.joblib only.

Why not on our exact 500k train rows: results/processed only stores already-scaled X_flow, and the
subsampling code that produced it is not in the repository; cesnet-datazoo's own train_size=500000
sample does NOT reproduce it (checked per-class counts). We therefore fit on cesnet-datazoo's stratified
500,000-flow sample of the same train split (W-2021-40 train part, <500 rule as
min_train_samples_per_app=500, datazoo default random_state=420). Train-only: no val/test rows used.

Functional check: 200,000 datazoo test flows (W-2021-41) -> src/preprocess.build_flow_vector with the new
scaler -> saved final MLP (seed 1) -> macro-F1, compared with the logged MLP seed-1 test macro-F1.
Writes results/scaler_refit.json.
"""
import os
import sys
import json
import hashlib
import importlib.util

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
from preprocess import build_flow_vector  # noqa: E402
from cesnet_datazoo.datasets import CESNET_TLS22  # noqa: E402
from cesnet_datazoo.config import DatasetConfig, AppSelection  # noqa: E402


def main():
    ds = CESNET_TLS22(data_root="data/CESNET-TLS22", size="XS", silent=True)
    ds.set_dataset_config_and_initialize(DatasetConfig(
        dataset=ds, apps_selection=AppSelection.ALL_KNOWN, train_period_name="W-2021-40",
        test_period_name="W-2021-41", train_size=500000, val_known_size=200000, test_known_size=200000,
        min_train_samples_per_app=500, need_val_set=False,
        train_workers=0, test_workers=0))
    train_df, test_df = ds.get_train_df(), ds.get_test_df()

    _, scaler = build_flow_vector(train_df, fit_scaler=True)
    joblib.dump(scaler, "results/scaler_refit_dz_sample.joblib")
    feature_order = json.load(open("artifacts/feature_order.json"))

    # map datazoo labels (encoded over its 183 known apps) -> our class indices via service names
    label_map = json.load(open("artifacts/label_map.json"))
    name_to_idx = {v["service_name"]: int(k) for k, v in label_map.items()}
    dz_apps = list(ds.get_known_apps())
    y_test = np.array([name_to_idx[dz_apps[a]] for a in test_df["APP"].values])

    X_test, _ = build_flow_vector(test_df, scaler=scaler)
    spec = importlib.util.spec_from_file_location("umf", "src/update_mlp_final.py")
    umf = importlib.util.module_from_spec(spec); spec.loader.exec_module(umf)
    net = umf.FlowMLPFinal(11, 183)
    net.load_state_dict(torch.load("models/checkpoints/temp_final_mlp_seed1.pt", map_location="cpu"))
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(X_test)).argmax(1).numpy()
    logged = json.load(open("results/predictions/mlp_seed1_metrics.json"))["test_macro_f1"]

    out = {
        "fit_rows": int(len(train_df)),
        "fit_source": "cesnet-datazoo stratified train_size=500000 sample of W-2021-40 train split (train-only)",
        "mean": dict(zip(feature_order, map(float, scaler.mean_))),
        "scale": dict(zip(feature_order, map(float, scaler.scale_))),
        "mean_all_zero": bool(np.allclose(scaler.mean_, 0)), "scale_all_one": bool(np.allclose(scaler.scale_, 1)),
        "check_mlp_seed1_test_macro_f1_on_datazoo_test_sample": float(f1_score(y_test, pred, average="macro")),
        "check_logged_mlp_seed1_test_macro_f1": float(logged),
        "check_test_rows": int(len(y_test)),
        "saved_to": "results/scaler_refit_dz_sample.joblib",
        "sha256": hashlib.sha256(open("results/scaler_refit_dz_sample.joblib", "rb").read()).hexdigest(),
    }
    json.dump(out, open("results/scaler_refit.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":  # guard required: datazoo DataLoader workers use spawn on macOS
    main()
