"""
src/error_analysis.py
Error Analysis module for CESNET-TLS22 project.
Identifies top confused service (APP) pairs, lowest F1 score services,
and generates summary error report using mapped service names.
"""

import os
import json
import numpy as np
import pandas as pd


def perform_error_analysis() -> None:
    """Performs error analysis on the best performing model (1D-CNN) using mapped service names."""
    pred_dir = "results/predictions"
    processed_dir = "results/processed"
    table_dir = "results/tables"

    # meta.json oku
    meta_path = os.path.join(processed_dir, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    categories = meta["categories"]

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

    # 1D-CNN tahmin verisini yukle (en iyi model)
    cnn_preds_path = os.path.join(pred_dir, "cnn_seed1_preds.npz")
    if not os.path.exists(cnn_preds_path):
        print(f"Hata: {cnn_preds_path} bulunamadi!")
        return

    cnn_preds = np.load(cnn_preds_path)
    y_true = cnn_preds["y_test_true"]
    y_pred = cnn_preds["y_test_pred"]

    # 1. En Çok Karistirilan 5 Servis Çifti
    confusion_pairs = {}
    for t, p in zip(y_true, y_pred):
        if t != p:
            true_name = resolve_service_name(t)
            pred_name = resolve_service_name(p)
            pair = (true_name, pred_name)
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1

    sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:5]

    print("\n=======================================================")
    print("                 ERROR ANALYSIS REPORT                 ")
    print("=======================================================")

    print("\n--- Top 5 Most Confused service (APP) Pairs (1D-CNN) ---")
    for (true_serv, pred_serv), count in sorted_pairs:
        print(f"True: '{true_serv}' ---> Predicted: '{pred_serv}' | Count: {count}")

    # 2. En Dusuk F1 Skoruna Sahip Zayif Servisler
    table3_path = os.path.join(table_dir, "table3_per_class_f1.csv")
    if os.path.exists(table3_path):
        df_f1 = pd.read_csv(table3_path)
        lowest_cnn = df_f1.sort_values(by="1DCNN_F1").head(5)

        print("\n--- Top 5 Weakest Services for 1D-CNN (Lowest F1) ---")
        for _, row in lowest_cnn.iterrows():
            serv_name = row["Service_Name"] if "Service_Name" in row else row["Category"]
            print(
                f"Service: '{serv_name}' | "
                f"1D-CNN F1: {row['1DCNN_F1']:.4f} | "
                f"RF F1: {row['RF_F1']:.4f} | "
                f"MLP F1: {row['MLP_F1']:.4f}"
            )

    print("\n=======================================================\n")


if __name__ == "__main__":
    perform_error_analysis()