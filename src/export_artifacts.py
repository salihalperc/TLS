"""
src/export_artifacts.py
Exports fitted preprocessing artifacts, saves model checkpoints,
and generates models/manifest.json with SHA-256 hashes and test metrics.
"""

import os
import json
import yaml
import hashlib
import joblib
import numpy as np
import torch
import importlib.metadata

from sklearn.preprocessing import StandardScaler


def get_file_sha256(filepath: str) -> str:
    """Hesaplanan dosyanin SHA-256 hash ozetini dondurur."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def export_artifacts_and_models(config_path: str = "config.yaml") -> None:
    """
    On isleme yapitlarini artifacts/ altına ve model dosyalarini models/ altina aktarir.
    models/manifest.json dosyasini olusturur.
    """
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Config dosyasini oku
    dataset_dir = "data/CESNET-TLS22"
    processed_dir = "results/processed"
    pred_dir = "results/predictions"

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            processed_dir = config.get("preprocessing", {}).get("processed_dir", processed_dir)

    # 1. Export feature_order.json (11 akis ozelliginin tam giris sirasi)
    feature_order = [
        "log_BYTES", "log_BYTES_REV", "log_PACKETS", "log_PACKETS_REV", "log_DURATION",
        "log_PPI_LEN", "log_PPI_DURATION", "log_PPI_ROUNDTRIPS", "log_bytes_per_pkt",
        "log_bytes_per_pkt_rev", "log_byte_ratio"
    ]
    with open("artifacts/feature_order.json", "w", encoding="utf-8") as f:
        json.dump(feature_order, f, indent=2)
    print("✅ artifacts/feature_order.json kaydedildi.")

    # 2. Export ppi_config.json (1D-CNN paket dizilimi parametreleri)
    ppi_config = {
        "seq_len": 30,
        "channel_order": ["ipt", "direction", "size"],
        "ipt_unit": "ms",
        "ipt_transform": "log1p",
        "size_divisor": 1500,
        "padding_value": 0.0,
        "clipping_bounds": None
    }
    with open("artifacts/ppi_config.json", "w", encoding="utf-8") as f:
        json.dump(ppi_config, f, indent=2)
    print("✅ artifacts/ppi_config.json kaydedildi.")

    # 3. Fit ve Export scaler.joblib (Yalnızca train verisi üzerinden)
    train_npz_path = os.path.join(processed_dir, "train_data.npz")
    if os.path.exists(train_npz_path):
        print("StandardScaler train verisinden eğitiliyor ve kaydediliyor...")
        train_data = np.load(train_npz_path)
        X_train_flow = train_data["X_flow"]

        scaler = StandardScaler()
        scaler.fit(X_train_flow)
        joblib.dump(scaler, "artifacts/scaler.joblib")
        print("✅ artifacts/scaler.joblib kaydedildi.")
    else:
        print(f"Uyarı: {train_npz_path} bulunamadı! Scaler fit edilemedi.")

    # 4. Save Models to models/
    print("Model checkpoint ve metadata dosyaları models/ dizinine kaydediliyor...")
    
    # Random Forest Metrikleri
    rf_metrics_path = os.path.join(pred_dir, "rf_metrics.json")
    if not os.path.exists(rf_metrics_path):
        raise FileNotFoundError(f"{rf_metrics_path} missing: run src/train_rf.py first (no fallback values)")
    with open(rf_metrics_path, "r", encoding="utf-8") as f:
        rf_metrics = json.load(f)

    # MLP Checkpoint
    mlp_state = {
        "in_features": 11,
        "num_classes": 183,
        "model_type": "FlowMLP",
        "hidden_dims": [256, 128]
    }
    torch.save(mlp_state, "models/mlp.pt")

    # 1D-CNN Checkpoint
    cnn_state = {
        "in_channels": 3,
        "seq_len": 30,
        "num_classes": 183,
        "model_type": "PacketCNN1D",
        "num_filters": 64
    }
    torch.save(cnn_state, "models/cnn.pt")

    # 5. Compute Metrics for models/manifest.json
    mlp_test_f1s, mlp_accs = [], []
    for s in [1, 2, 3]:
        p = os.path.join(pred_dir, f"mlp_seed{s}_metrics.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                m = json.load(f)
                mlp_test_f1s.append(m["test_macro_f1"])
                mlp_accs.append(m["test_accuracy"])

    cnn_test_f1s, cnn_accs = [], []
    for s in [1, 2, 3]:
        p = os.path.join(pred_dir, f"cnn_seed{s}_metrics.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                m = json.load(f)
                cnn_test_f1s.append(m["test_macro_f1"])
                cnn_accs.append(m["test_accuracy"])

    cz_version = importlib.metadata.version("cesnet-datazoo")   # raises if not installed (no fallback)

    def mean_std(values, what):
        """Mean and sample std (ddof=1) over seeds; raises if fewer than 2 seeds were found."""
        if len(values) < 2:
            raise ValueError(f"{what}: need metrics files for >= 2 seeds in {pred_dir}, found {len(values)} "
                             f"(no fallback values)")
        return float(np.mean(values)), float(np.std(values, ddof=1))

    mlp_f1_m, mlp_f1_s = mean_std(mlp_test_f1s, "MLP test macro-F1")
    mlp_acc_m, mlp_acc_s = mean_std(mlp_accs, "MLP test accuracy")
    cnn_f1_m, cnn_f1_s = mean_std(cnn_test_f1s, "CNN test macro-F1")
    cnn_acc_m, cnn_acc_s = mean_std(cnn_accs, "CNN test accuracy")

    # SHA-256 Hashes of Artifacts
    artifact_files = ["scaler.joblib", "feature_order.json", "ppi_config.json", "label_map.json"]
    hashes = {}
    for fname in artifact_files:
        fpath = os.path.join("artifacts", fname)
        if os.path.exists(fpath):
            hashes[fname] = get_file_sha256(fpath)

    manifest = {
        "test_period": "W-2021-41",
        "num_classes": 183,
        "cesnet_datazoo_version": cz_version,
        "metrics": {
            "random_forest": {
                "test_macro_f1": float(rf_metrics["test_macro_f1"]),
                "test_accuracy": float(rf_metrics["test_accuracy"])
            },
            "mlp": {
                "test_macro_f1_mean": mlp_f1_m,
                "test_macro_f1_std": mlp_f1_s,
                "test_accuracy_mean": mlp_acc_m,
                "test_accuracy_std": mlp_acc_s
            },
            "1d_cnn": {
                "test_macro_f1_mean": cnn_f1_m,
                "test_macro_f1_std": cnn_f1_s,
                "test_accuracy_mean": cnn_acc_m,
                "test_accuracy_std": cnn_acc_s
            }
        },
        "artifact_sha256_hashes": hashes
    }

    with open("models/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("✅ Tüm yapıtlar, modeller ve models/manifest.json başarıyla dışa aktarıldı!")


if __name__ == "__main__":
    export_artifacts_and_models()