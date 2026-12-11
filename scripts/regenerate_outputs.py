"""
scripts/regenerate_outputs.py
Rebuilds report outputs ONLY from verified files (no hardcoded numbers):
  inputs : results/verified_numbers.json, results/rf_train_eval.json, results/preprocessing_parity.json,
           results/processed/meta.json, prediction .npz files, artifacts/label_map.json
           (results/scaler_refit.json, results/subset_reproducibility.json, cnn_seed1_retrain_metrics.json:
            archived-run files, used only if present in results/; they are not for the chronological build)
  outputs: results/run_details.json, results/tables/table2_main_results.csv,
           results/tables/table3_per_class_f1.csv,
           results/figures/{eda_class_distribution, per_class_f1_comparison, confusion_matrix_best_model,
                            confusion_matrix_top20, val_vs_test_drop}.png
Run: venv/bin/python scripts/regenerate_outputs.py   (after scripts/verify_report_numbers.py)
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "src")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from plots import (plot_eda_class_distribution, plot_per_class_f1_comparison,  # noqa: E402
                   plot_confusion_matrix)

PRED, FIG, TAB = "results/predictions", "results/figures", "results/tables"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


V = load("results/verified_numbers.json")
RF = load("results/rf_train_eval.json")
SC = load("results/scaler_refit.json")
PAR = load("results/preprocessing_parity.json")
SUB = load("results/subset_reproducibility.json")
CNN_RT = load(f"{PRED}/cnn_seed1_retrain_metrics.json")
meta = load("results/processed/meta.json")
label_map = load("artifacts/label_map.json")
K = meta["num_classes"]
names = [label_map[str(i)]["service_name"] for i in range(K)]
M = V["metrics"]


def pm(d, nd=4):
    return f"{d['mean']:.{nd}f} ± {d['std_ddof1']:.{nd}f}"


# ---------------- table2 ----------------
cnn_train = pm(V["cnn_train_macro_f1"]) if "mean" in V.get("cnn_train_macro_f1", {}) else "TBD"
rfp = RF["params"]
D = meta["data_config"]
VAL_LABEL = f"Validation ({D['val_period_name']})"
TEST_LABEL = f"Test ({D['test_period_name']})"
tt = lambda k: pm(M[k]["train_time_sec"], 0) if M[k].get("train_time_sec") else "TBD"
table2 = pd.DataFrame([
    {"Model": "Random Forest", "n_seeds": 1, "Train Macro-F1": f"{RF['train_macro_f1']:.4f}",
     "Val Macro-F1": f"{M['rf']['val_macro_f1']:.4f}", "Test Macro-F1": f"{M['rf']['test_macro_f1']:.4f}",
     "Test Accuracy": f"{M['rf']['test_accuracy']:.4f}", "Test Weighted-F1": f"{M['rf']['test_weighted_f1']:.4f}",
     "Train Time (s)": f"{M['rf']['config_from_rf_metrics_json']['train_time_sec']:.1f}",
     "CPU ms / 1k flows": f"{RF['inference_cpu_1k_ms']['mean_ms']:.1f}",
     "Parameters / Config": f"{rfp['n_estimators']} trees, max_depth {rfp['max_depth']}, "
                            f"min_samples_leaf {rfp['min_samples_leaf']}"},
    {"Model": "MLP (no dropout)", "n_seeds": 5, "Train Macro-F1": pm(V["mlp_train_macro_f1"]),
     "Val Macro-F1": pm(M["mlp"]["val_macro_f1"]), "Test Macro-F1": pm(M["mlp"]["test_macro_f1"]),
     "Test Accuracy": pm(M["mlp"]["test_accuracy"]), "Test Weighted-F1": pm(M["mlp"]["test_weighted_f1"]),
     "Train Time (s)": tt("mlp"),
     "CPU ms / 1k flows": f"{V['inference_cpu_1k']['mlp_final_seed1']['mean_ms']:.2f}",
     "Parameters / Config": f"{V['params']['mlp_final_no_dropout_FlowMLPFinal']:,}"},
    {"Model": "1D-CNN", "n_seeds": 3, "Train Macro-F1": cnn_train,
     "Val Macro-F1": pm(M["cnn"]["val_macro_f1"]), "Test Macro-F1": pm(M["cnn"]["test_macro_f1"]),
     "Test Accuracy": pm(M["cnn"]["test_accuracy"]), "Test Weighted-F1": pm(M["cnn"]["test_weighted_f1"]),
     "Train Time (s)": tt("cnn"),
     "CPU ms / 1k flows": f"{V['inference_cpu_1k']['cnn_PacketCNN1D']['mean_ms']:.1f}",
     "Parameters / Config": f"{V['params']['cnn_PacketCNN1D']:,}"},
])
table2.to_csv(f"{TAB}/table2_main_results.csv", index=False)
print(table2.to_string(index=False))

# ---------------- table3 (per-class test F1; RF, MLP seed 1, CNN seed 1) ----------------
rf_p, mlp_p, cnn_p = (np.load(f"{PRED}/{f}") for f in ["rf_preds.npz", "mlp_seed1_preds.npz", "cnn_seed1_preds.npz"])
y = rf_p["y_test_true"]
assert (y == mlp_p["y_test_true"]).all() and (y == cnn_p["y_test_true"]).all()
per = {k: f1_score(y, p["y_test_pred"], average=None, labels=range(K), zero_division=0)
       for k, p in [("RF_F1", rf_p), ("MLP_F1", mlp_p), ("1DCNN_F1", cnn_p)]}
table3 = pd.DataFrame({"Class_Index": range(K), "Service_Name": names,
                       "Test_Support": np.bincount(y, minlength=K), **{k: np.round(v, 4) for k, v in per.items()}})
table3.to_csv(f"{TAB}/table3_per_class_f1.csv", index=False)

# ---------------- figures with service names ----------------
y_train = np.load("results/processed/train_data.npz")["y"]
plot_eda_class_distribution(y_train, [str(i) for i in range(K)], f"{FIG}/eda_class_distribution.png")
plot_per_class_f1_comparison(f"{TAB}/table3_per_class_f1.csv", f"{FIG}/per_class_f1_comparison.png")

cm = confusion_matrix(y, cnn_p["y_test_pred"], labels=range(K))
cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
plot_confusion_matrix(cm_norm, names, f"{FIG}/confusion_matrix_best_model.png",
                      title="1D-CNN (seed 1) row-normalised confusion matrix, all 183 services (test)")

off = cm.copy(); np.fill_diagonal(off, 0)
top20 = np.argsort(off.sum(1))[::-1][:20]  # classes with most misclassified test flows
sub = cm_norm[np.ix_(top20, top20)]
fig, ax = plt.subplots(figsize=(13, 11))
im = ax.imshow(sub, cmap="Blues", vmin=0, vmax=max(sub[~np.eye(20, dtype=bool)].max(), 1e-6))
ax.set_xticks(range(20)); ax.set_yticks(range(20))
ax.set_xticklabels([names[i] for i in top20], rotation=90, fontsize=8)
ax.set_yticklabels([f"{names[i]} ({off[i].sum()})" for i in top20], fontsize=8)
for i in range(20):
    for j in range(20):
        if sub[i, j] >= 0.01:
            ax.text(j, i, f"{sub[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if sub[i, j] > 0.5 * im.get_clim()[1] else "black")
ax.set_xlabel("Predicted service"); ax.set_ylabel("True service (misclassified test flows)")
ax.set_title("1D-CNN (seed 1): 20 services with most misclassified test flows\n"
             "row-normalised over all 183 predictions; colour scale capped at max off-diagonal value")
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrix_top20.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8, 6))
models = [("Random Forest", M["rf"]["val_macro_f1"], 0, M["rf"]["test_macro_f1"], 0),
          ("MLP (n=5)", M["mlp"]["val_macro_f1"]["mean"], M["mlp"]["val_macro_f1"]["std_ddof1"],
           M["mlp"]["test_macro_f1"]["mean"], M["mlp"]["test_macro_f1"]["std_ddof1"]),
          ("1D-CNN (n=3)", M["cnn"]["val_macro_f1"]["mean"], M["cnn"]["val_macro_f1"]["std_ddof1"],
           M["cnn"]["test_macro_f1"]["mean"], M["cnn"]["test_macro_f1"]["std_ddof1"])]
x = np.arange(3)
ax.bar(x - 0.175, [m[1] for m in models], 0.35, yerr=[m[2] for m in models], label=VAL_LABEL, color="#3498db", capsize=4)
ax.bar(x + 0.175, [m[3] for m in models], 0.35, yerr=[m[4] for m in models], label=TEST_LABEL, color="#e74c3c", capsize=4)
for i, m in enumerate(models):
    ax.text(i, max(m[1], m[3]) + 0.03, f"−{(m[1] - m[3]) * 100:.2f} pp", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in models]); ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1")
ax.set_title("Validation vs. test macro-F1 (error bars: sample std over seeds)"); ax.legend(loc="upper left")
plt.tight_layout(); plt.savefig(f"{FIG}/val_vs_test_drop.png", dpi=150); plt.close()

# ---------------- run_details.json ----------------
dz = V.get("datazoo", {})
optional = {k: v for k, v in [("scaler_refit", SC), ("subset_reproducibility", SUB), ("cnn_seed1_retrain", CNN_RT)] if v}
run_details = {
    "_source": "generated by scripts/regenerate_outputs.py from results/verified_numbers.json, "
               "results/rf_train_eval.json, results/preprocessing_parity.json, results/processed/meta.json",
    "splits": V["splits"],
    "split_construction": {
        "method": "chronological (config.yaml data, src/data.py): train = train_dates, validation = val_dates "
                  "(datazoo val_approach VALIDATION_DATES), test = test_period_name",
        "train_dates": D["train_dates"], "val_dates": D["val_dates"], "test_period": D["test_period_name"],
        "test_dates": meta["test_dates"],
        "subsampling": f"datazoo seeded uniform subsets (train_size / val_known_size / test_known_size, "
                       f"random_state {D['random_state']}); reproducible, index hashes in results/processed/meta.json",
        "full_split_sizes_kept_classes": dz.get("full_split_sizes_kept_classes"),
        "subsample_ratio_train_by_class_min_median_max": dz.get("subsample_ratio_train_by_class_min_median_max"),
        "effective_train_val_ratio": [V["splits"]["train_frac_of_train_val"], V["splits"]["val_frac_of_train_val"]],
    },
    "rows_removed_in_cleaning": "TBD (previous value was a hardcoded string)",
    "rare_class_filter": {"threshold": D["min_train_samples_per_app"],
                          "counted_on_dates": dz.get("filter_counted_on_dates"),
                          "counts_include_val_date": dz.get("filter_counts_include_val_date"),
                          "classes_changed_if_val_date_were_counted": dz.get("classes_changed_if_val_date_were_counted"),
                          "removed_classes": dz.get("removed_classes"),
                          "min_full_train_count_of_kept_classes": dz.get("min_full_train_count_of_kept_classes")},
    "zotero": dz.get("zotero_counts_full_vs_ours"),
    "train_macro_f1": {"Random Forest": RF["train_macro_f1"],
                       "MLP (no dropout, 5 seeds)": V["mlp_train_macro_f1"],
                       "1D-CNN (3 seeds)": V.get("cnn_train_macro_f1")},
    "epochs_and_time_from_logs": V["training_logs"],
    "cnn_metrics_json": V.get("cnn_metrics_json"),
    "class_weighting": {"random_forest": "class_weight='balanced_subsample' (src/train_rf.py)",
                        "mlp_final": "CrossEntropyLoss, sklearn compute_class_weight('balanced') (src/update_mlp_final.py)",
                        "cnn": "CrossEntropyLoss weighted by meta.json class_weights = 1/sqrt(n_c) normalised to mean 1 "
                               "(src/train_nn.py)", "meta_check": V["class_weights_meta"]},
    "rf_config": RF["params"],
    "cpu_inference_ms_per_1000_flows": {"random_forest": RF["inference_cpu_1k_ms"],
                                        "mlp": V["inference_cpu_1k"]["mlp_final_seed1"],
                                        "cnn": V["inference_cpu_1k"]["cnn_PacketCNN1D"],
                                        "torch_threads": V["inference_cpu_1k"]["torch_threads"]},
    "scaler": {"artifact": "artifacts/scaler.joblib = StandardScaler fitted on the train split by src/preprocess.py "
                           "(copy of results/processed/scaler.joblib)"},
    "preprocessing_parity": PAR,
    "cnn_per_day": V.get("cnn_per_day"),
    "environment": V["environment"],
    **optional,
}
json.dump(run_details, open("results/run_details.json", "w"), indent=2, ensure_ascii=False)
print("wrote run_details.json, table2, table3, figures")
