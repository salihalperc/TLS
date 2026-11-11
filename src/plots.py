"""
src/plots.py
Plotting module for CESNET-TLS22 project.
Generates and saves figures using service (APP) names mapped from artifacts/label_map.json.
Uses consistent color coding across models:
  - Random Forest: #1f77b4 (Blue)
  - MLP: #ff7f0e (Orange)
  - 1D-CNN: #2ca02c (Green)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional

# Matplotlib varsayılan stilini ayarla
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

MODEL_COLORS = {
    "Random Forest": "#1f77b4",
    "MLP": "#ff7f0e",
    "1D-CNN": "#2ca02c"
}


def load_label_map(label_map_path: str = "artifacts/label_map.json") -> dict:
    """label_map.json dosyasini yukler."""
    if os.path.exists(label_map_path):
        with open(label_map_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def get_service_name(label_map: dict, idx_or_code) -> str:
    """Sinif indeksini veya ham kodunu okunabilir servis ismine donusturur."""
    str_key = str(idx_or_code)
    if str_key in label_map:
        return label_map[str_key]["service_name"]
    clean_code = str(int(float(idx_or_code))) if str_key.replace('.', '', 1).isdigit() else str_key
    for v in label_map.values():
        if str(v.get("app_code")) == clean_code:
            return v.get("service_name", f"Service_{clean_code}")
    return f"Service_{clean_code}"


def plot_eda_class_distribution(y_train: np.ndarray, categories: List[str], save_path: str) -> None:
    """Egitim kümesindeki servis (APP) dagilimini cizer."""
    label_map = load_label_map()
    service_names = [get_service_name(label_map, cat) for cat in categories]
    counts = np.bincount(y_train, minlength=len(categories))
    df_counts = pd.DataFrame({"Service": service_names, "Count": counts}).sort_values(by="Count", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, len(categories) * 0.25)))
    ax.barh(df_counts["Service"], df_counts["Count"], color="#34495e", edgecolor="none")
    ax.set_xlabel("Number of Flows", fontsize=12, fontweight="bold")
    ax.set_ylabel("service (APP)", fontsize=12, fontweight="bold")
    ax.set_title("Training Set service (APP) Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_eda_feature_histograms(df_raw: pd.DataFrame, cont_cols: List[str], save_path: str) -> None:
    """Akis ozelliklerinin ham ve log1p donusumu sonrasi histogramlarini cizer."""
    n_cols = len(cont_cols)
    fig, axes = plt.subplots(n_cols, 2, figsize=(12, 3 * n_cols))

    for i, col in enumerate(cont_cols):
        if col in df_raw.columns:
            vals = df_raw[col].dropna().values
            log_vals = np.log1p(np.maximum(vals, 0))

            axes[i, 0].hist(vals, bins=40, color="#2980b9", alpha=0.7, edgecolor="black")
            axes[i, 0].set_title(f"{col} (Raw)", fontsize=10, fontweight="bold")
            axes[i, 0].set_yscale("log")

            axes[i, 1].hist(log_vals, bins=40, color="#27ae60", alpha=0.7, edgecolor="black")
            axes[i, 1].set_title(f"{col} (log1p)", fontsize=10, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_eda_ppi_lengths(df_raw: pd.DataFrame, save_path: str) -> None:
    """PPI paket dizilimi uzunluklarinin dagilimini cizer."""
    if "PPI" not in df_raw.columns:
        return

    # datazoo pads every PPI to 30 columns, so len(ppi[0]) is always 30; count real packets (direction != 0)
    lengths = [int((np.asarray(ppi)[1] != 0).sum()) for ppi in df_raw["PPI"].dropna()
               if isinstance(ppi, (list, tuple, np.ndarray)) and len(ppi) > 0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(lengths, bins=range(1, 35), color="#8e44ad", alpha=0.7, edgecolor="black", align="left")
    ax.set_xlabel("PPI Sequence Length (Packets)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Flow Count", fontsize=12, fontweight="bold")
    ax.set_title("Distribution of Packet Sequence (PPI) Lengths", fontsize=14, fontweight="bold")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_learning_curves(mlp_log_csv: str, cnn_log_csv: str, save_path: str) -> None:
    """MLP ve 1D-CNN ogrenme egrilerini cizer."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    logs = {}
    if os.path.exists(mlp_log_csv):
        logs["MLP"] = pd.read_csv(mlp_log_csv)
    if os.path.exists(cnn_log_csv):
        logs["1D-CNN"] = pd.read_csv(cnn_log_csv)

    for name, df_log in logs.items():
        color = MODEL_COLORS.get(name, "black")
        epochs = df_log["epoch"]

        axes[0].plot(epochs, df_log["train_loss"], label=f"{name} Train", color=color, linestyle="--")
        axes[1].plot(epochs, df_log["val_loss"], label=f"{name} Val", color=color)
        axes[2].plot(epochs, df_log["val_macro_f1"], label=f"{name} Val F1", color=color, linewidth=2)

    axes[0].set_title("Training Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].set_title("Validation Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    axes[2].set_title("Validation Macro-F1", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm_normalized: np.ndarray, categories: List[str], save_path: str, title: str = "Row-Normalized Confusion Matrix") -> None:
    """Satir-normalizasyonlu karisiklik matrisini cizer."""
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm_normalized, xticklabels=False, yticklabels=False, cmap="Blues", ax=ax, cbar_kws={'label': 'Normalized Proportion'})
    ax.set_xlabel("Predicted service (APP)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True service (APP)", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_per_class_f1_comparison(table3_csv: str, save_path: str) -> None:
    """Servis bazli F1 skorlarinin modeller arasindaki karsilastirmasini cizer."""
    if not os.path.exists(table3_csv):
        return

    df = pd.read_csv(table3_csv)
    df_sample = df.head(30)

    x = np.arange(len(df_sample))
    width = 0.25

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.bar(x - width, df_sample["RF_F1"], width, label="Random Forest", color=MODEL_COLORS["Random Forest"])
    ax.bar(x, df_sample["MLP_F1"], width, label="MLP", color=MODEL_COLORS["MLP"])
    ax.bar(x + width, df_sample["1DCNN_F1"], width, label="1D-CNN", color=MODEL_COLORS["1D-CNN"])

    ax.set_ylabel("Test F1 Score", fontsize=12, fontweight="bold")
    ax.set_xlabel("service (APP)", fontsize=12, fontweight="bold")
    ax.set_title("Per-Service F1 Score Comparison Across Models (Sample Services)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    
    # Service_Name sutununu kullan, yoksa Category sutununu
    label_col = "Service_Name" if "Service_Name" in df_sample.columns else "Category"
    ax.set_xticklabels(df_sample[label_col], rotation=90, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_rf_feature_importances(importances: np.ndarray, feature_names: List[str], save_path: str, top_n: int = 15) -> None:
    """Random Forest ozellik onem derecelerini cizer."""
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_imps = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_features[::-1], top_imps[::-1], color=MODEL_COLORS["Random Forest"], edgecolor="black")
    ax.set_xlabel("Relative Importance", fontsize=12, fontweight="bold")
    ax.set_ylabel("Feature Name", fontsize=12, fontweight="bold")
    ax.set_title(f"Top {top_n} Random Forest Feature Importances", fontsize=14, fontweight="bold")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_val_vs_test_drop(results_dict: Dict[str, Dict[str, float]], save_path: str) -> None:
    """Validation ve Test Macro-F1 basarim dususunu (RQ3) cizer."""
    models = list(results_dict.keys())
    val_scores = [results_dict[m]["val"] for m in models]
    test_scores = [results_dict[m]["test"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(x - width/2, val_scores, width, label="Validation (W-2021-40)", color="#3498db")
    ax.bar(x + width/2, test_scores, width, label="Test (W-2021-41)", color="#e74c3c")

    ax.set_ylabel("Macro-F1 Score", fontsize=12, fontweight="bold")
    ax.set_title("Validation vs. Test Macro-F1 (Generalization Drop Over Time)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()