"""
src/evaluate.py
Evaluation script for CESNET-TLS22 project.
Loads saved predictions from results/predictions/, maps class codes to service (APP) names
using artifacts/label_map.json, generates formatted evaluation tables (Section 8.2),
and triggers figure generation (Section 8.3).
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from plots import (
    plot_learning_curves,
    plot_confusion_matrix,
    plot_per_class_f1_comparison,
    plot_val_vs_test_drop
)


def evaluate_all() -> None:
    """
    Executes full evaluation pipeline using mapped service (APP) names.
    Generates Tables 1-3 and Figures 2, 3, 4, 6.
    """
    pred_dir = "results/predictions"
    processed_dir = "results/processed"
    log_dir = "results/logs"
    table_dir = "results/tables"
    fig_dir = "results/figures"

    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Meta bilgilerini yukle
    meta_path = os.path.join(processed_dir, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    categories = meta["categories"]
    num_classes = meta["num_classes"]

    # artifacts/label_map.json yukle
    label_map_path = "artifacts/label_map.json"
    label_map = {}
    if os.path.exists(label_map_path):
        with open(label_map_path, "r", encoding="utf-8") as f:
            label_map = json.load(f)

    def resolve_service_name(idx_or_code) -> str:
        str_key = str(idx_or_code)
        if str_key in label_map:
            return label_map[str_key]["service_name"]
        clean_code = str(int(float(idx_or_code))) if str_key.replace('.', '', 1).isdigit() else str_key
        for v in label_map.values():
            if str(v.get("app_code")) == clean_code:
                return v.get("service_name", f"Service_{clean_code}")
        return f"Service_{clean_code}"

    # ---------------------------------------------------------
    # 1. Dataset Summary Table (Table 1)
    # ---------------------------------------------------------
    table1_df = pd.DataFrame({
        "Set": ["Train", "Validation", "Test"],
        "Flows": [meta["train_samples"], meta["val_samples"], meta["test_samples"]],
        "Target Services (APP)": [num_classes, num_classes, num_classes]
    })
    table1_path = os.path.join(table_dir, "table1_dataset_summary.csv")
    table1_df.to_csv(table1_path, index=False)
    print("\n--- Table 1: Dataset Summary ---")
    print(table1_df.to_string(index=False))

    # ---------------------------------------------------------
    # 2. Main Results Table (Table 2)
    # ---------------------------------------------------------
    rf_metrics_path = os.path.join(pred_dir, "rf_metrics.json")
    with open(rf_metrics_path, "r", encoding="utf-8") as f:
        rf_metrics = json.load(f)

    # MLP metriklerini 3 seed uzerinden yukle
    mlp_val_f1s, mlp_test_f1s, mlp_accs, mlp_wf1s, mlp_times = [], [], [], [], []
    for s in [1, 2, 3]:
        with open(os.path.join(pred_dir, f"mlp_seed{s}_metrics.json"), "r", encoding="utf-8") as f:
            m = json.load(f)
            mlp_val_f1s.append(m["val_macro_f1"])
            mlp_test_f1s.append(m["test_macro_f1"])
            mlp_accs.append(m["test_accuracy"])
            mlp_wf1s.append(m["test_weighted_f1"])
            mlp_times.append(m["train_time_sec"])

    # 1D-CNN metriklerini 3 seed uzerinden yukle
    cnn_val_f1s, cnn_test_f1s, cnn_accs, cnn_wf1s, cnn_times = [], [], [], [], []
    for s in [1, 2, 3]:
        with open(os.path.join(pred_dir, f"cnn_seed{s}_metrics.json"), "r", encoding="utf-8") as f:
            m = json.load(f)
            cnn_val_f1s.append(m["val_macro_f1"])
            cnn_test_f1s.append(m["test_macro_f1"])
            cnn_accs.append(m["test_accuracy"])
            cnn_wf1s.append(m["test_weighted_f1"])
            cnn_times.append(m["train_time_sec"])

    table2_data = [
        {
            "Model": "Random Forest",
            "Val Macro-F1": f"{rf_metrics['val_macro_f1']:.4f}",
            "Test Macro-F1": f"{rf_metrics['test_macro_f1']:.4f}",
            "Test Accuracy": f"{rf_metrics['test_accuracy']:.4f}",
            "Test Weighted-F1": f"{rf_metrics['test_weighted_f1']:.4f}",
            "Train Time (s)": f"{rf_metrics['train_time_sec']:.1f}",
            "Parameters / Config": f"300 trees (depth {rf_metrics['avg_tree_depth']:.1f})"
        },
        {
            "Model": "MLP (Flow Stats)",
            "Val Macro-F1": f"{np.mean(mlp_val_f1s):.4f} ± {np.std(mlp_val_f1s, ddof=1):.4f}",
            "Test Macro-F1": f"{np.mean(mlp_test_f1s):.4f} ± {np.std(mlp_test_f1s, ddof=1):.4f}",
            "Test Accuracy": f"{np.mean(mlp_accs):.4f} ± {np.std(mlp_accs, ddof=1):.4f}",
            "Test Weighted-F1": f"{np.mean(mlp_wf1s):.4f} ± {np.std(mlp_wf1s, ddof=1):.4f}",
            "Train Time (s)": f"{np.mean(mlp_times):.1f}",
            "Parameters / Config": "57,015"
        },
        {
            "Model": "1D-CNN (Packet Seq)",
            "Val Macro-F1": f"{np.mean(cnn_val_f1s):.4f} ± {np.std(cnn_val_f1s, ddof=1):.4f}",
            "Test Macro-F1": f"{np.mean(cnn_test_f1s):.4f} ± {np.std(cnn_test_f1s, ddof=1):.4f}",
            "Test Accuracy": f"{np.mean(cnn_accs):.4f} ± {np.std(cnn_accs, ddof=1):.4f}",
            "Test Weighted-F1": f"{np.mean(cnn_wf1s):.4f} ± {np.std(cnn_wf1s, ddof=1):.4f}",
            "Train Time (s)": f"{np.mean(cnn_times):.1f}",
            "Parameters / Config": "115,383"
        }
    ]

    table2_df = pd.DataFrame(table2_data)
    table2_path = os.path.join(table_dir, "table2_main_results.csv")
    table2_df.to_csv(table2_path, index=False)
    print("\n--- Table 2: Main Model Performance Results ---")
    print(table2_df.to_string(index=False))

    # ---------------------------------------------------------
    # 3. Per-Service Test F1 Comparison Table (Table 3)
    # ---------------------------------------------------------
    rf_preds = np.load(os.path.join(pred_dir, "rf_preds.npz"))
    mlp_preds = np.load(os.path.join(pred_dir, "mlp_seed1_preds.npz"))
    cnn_preds = np.load(os.path.join(pred_dir, "cnn_seed1_preds.npz"))

    y_test = rf_preds["y_test_true"]

    rf_per_class = f1_score(y_test, rf_preds["y_test_pred"], average=None, labels=range(num_classes))
    mlp_per_class = f1_score(y_test, mlp_preds["y_test_pred"], average=None, labels=range(num_classes))
    cnn_per_class = f1_score(y_test, cnn_preds["y_test_pred"], average=None, labels=range(num_classes))

    service_names = [resolve_service_name(idx) for idx in range(num_classes)]

    table3_df = pd.DataFrame({
        "Class_Index": range(num_classes),
        "Service_Name": service_names,
        "RF_F1": np.round(rf_per_class, 4),
        "MLP_F1": np.round(mlp_per_class, 4),
        "1DCNN_F1": np.round(cnn_per_class, 4)
    })
    table3_path = os.path.join(table_dir, "table3_per_class_f1.csv")
    table3_df.to_csv(table3_path, index=False)
    print(f"\nSaved Table 3 (Per-Service F1 Scores) to {table3_path}")

    # ---------------------------------------------------------
    # 4. Figures Generation (Section 8.3)
    # ---------------------------------------------------------
    plot_learning_curves(
        mlp_log_csv=os.path.join(log_dir, "mlp_seed1_log.csv"),
        cnn_log_csv=os.path.join(log_dir, "cnn_seed1_log.csv"),
        save_path=os.path.join(fig_dir, "learning_curves.png")
    )

    cm = confusion_matrix(y_test, cnn_preds["y_test_pred"], labels=range(num_classes))
    cm_norm = cm.astype('float') / np.maximum(cm.sum(axis=1, keepdims=True), 1e-6)
    plot_confusion_matrix(
        cm_normalized=cm_norm,
        categories=categories,
        save_path=os.path.join(fig_dir, "confusion_matrix_best_model.png"),
        title="1D-CNN Row-Normalized Confusion Matrix (Test Set)"
    )

    plot_per_class_f1_comparison(
        table3_csv=table3_path,
        save_path=os.path.join(fig_dir, "per_class_f1_comparison.png")
    )

    results_dict = {
        "Random Forest": {"val": rf_metrics["val_macro_f1"], "test": rf_metrics["test_macro_f1"]},
        "MLP": {"val": float(np.mean(mlp_val_f1s)), "test": float(np.mean(mlp_test_f1s))},
        "1D-CNN": {"val": float(np.mean(cnn_val_f1s)), "test": float(np.mean(cnn_test_f1s))}
    }
    plot_val_vs_test_drop(
        results_dict=results_dict,
        save_path=os.path.join(fig_dir, "val_vs_test_drop.png")
    )


if __name__ == "__main__":
    evaluate_all()