"""
scripts/rf_train_eval.py
Re-fits the final Random Forest with the exact configuration recorded in
results/predictions/rf_metrics.json (+ config.yaml seed / src/train_rf.py settings), checks that it
reproduces the saved val/test predictions, and measures:
  - train macro-F1 on the full train set (500,000 flows)
  - CPU inference latency for 1,000 test flows (warm-up + 3 runs)
Writes results/rf_train_eval.json, models/rf.joblib and results/predictions/rf_refit_preds.npz. No grid search.
"""
import os
import json
import joblib
import time
import yaml
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = "results/processed"
cfg = yaml.safe_load(open("config.yaml"))
rfm = json.load(open("results/predictions/rf_metrics.json"))
saved = np.load("results/predictions/rf_preds.npz")

tr, va, te = (np.load(f"{P}/{s}_data.npz") for s in ["train", "val", "test"])
Xtr, ytr = tr["X_flow"].astype(np.float32), tr["y"]

params = dict(n_estimators=rfm["n_estimators"], max_depth=rfm["best_params"]["max_depth"],
              min_samples_leaf=rfm["best_params"]["min_samples_leaf"], class_weight="balanced_subsample",
              n_jobs=4, random_state=cfg["seed"])
rf = RandomForestClassifier(**params)
t0 = time.perf_counter(); rf.fit(Xtr, ytr); fit_s = time.perf_counter() - t0

pv = rf.predict(va["X_flow"].astype(np.float32))
pt = rf.predict(te["X_flow"].astype(np.float32))
ptr = rf.predict(Xtr)

x1k = te["X_flow"][:1000].astype(np.float32)
rf.predict(x1k)  # warm-up
runs = []
for _ in range(3):
    t0 = time.perf_counter(); rf.predict(x1k); runs.append((time.perf_counter() - t0) * 1000)

out = {
    "params": params,
    "fit_time_s": fit_s,
    "reproduces_saved_val_preds_fraction": float((pv == saved["y_val_pred"]).mean()),
    "reproduces_saved_test_preds_fraction": float((pt == saved["y_test_pred"]).mean()),
    "train_macro_f1": float(f1_score(ytr, ptr, average="macro")),
    "train_accuracy": float(accuracy_score(ytr, ptr)),
    "val_macro_f1_refit": float(f1_score(va["y"], pv, average="macro")),
    "test_macro_f1_refit": float(f1_score(te["y"], pt, average="macro")),
    "inference_cpu_1k_ms": {"mean_ms": float(np.mean(runs)), "runs_ms": runs, "n_jobs": params["n_jobs"]},
}
os.makedirs("models", exist_ok=True)
t0 = time.perf_counter()
joblib.dump(rf, "models/rf.joblib", compress=3)
out["saved_model"] = {"path": "models/rf.joblib", "size_mb": os.path.getsize("models/rf.joblib") / 2**20,
                      "dump_time_s": time.perf_counter() - t0}
# predictions of the SAVED model (the original rf_preds.npz came from a run that is not bit-reproducible)
np.savez_compressed("results/predictions/rf_refit_preds.npz", y_val_true=va["y"], y_val_pred=pv,
                    y_test_true=te["y"], y_test_pred=pt, y_train_pred=ptr)
json.dump(out, open("results/rf_train_eval.json", "w"), indent=2)
print(json.dumps(out, indent=2))
