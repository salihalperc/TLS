"""
src/preprocess.py
Preprocessing module for CESNET-TLS22 project.
Handles flow statistics normalization, PPI sequence tensor construction using frozen artifacts,
and offline dataset preprocessing.
"""

import os
import json
import yaml
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional

from plots import plot_eda_feature_histograms, plot_eda_ppi_lengths, plot_eda_class_distribution


def load_artifacts(
    scaler_path: str = "artifacts/scaler.joblib",
    feature_order_path: str = "artifacts/feature_order.json",
    ppi_config_path: str = "artifacts/ppi_config.json"
) -> Tuple[Optional[Any], list, dict]:
    """
    Dondurulmus scaler, ozellik sirasi ve PPI yapilandirma yapitlarini yukler.
    """
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

    feature_order = []
    if os.path.exists(feature_order_path):
        with open(feature_order_path, "r", encoding="utf-8") as f:
            feature_order = json.load(f)

    ppi_config = {}
    if os.path.exists(ppi_config_path):
        with open(ppi_config_path, "r", encoding="utf-8") as f:
            ppi_config = json.load(f)

    return scaler, feature_order, ppi_config


def build_flow_vector(
    df: pd.DataFrame,
    scaler: Optional[Any] = None,
    scaler_path: str = "artifacts/scaler.joblib",
    feature_order_path: str = "artifacts/feature_order.json",
    fit_scaler: bool = False
) -> Tuple[np.ndarray, Any]:
    """
    Ham akis istatistiklerini 11 boyutlu normalize edilmis matrise donusturur.
    Scaler verilirse veya yuklenirse transform uygular. fit_scaler=True ise yalnizca train verisinde fit eder.
    """
    if scaler is None and os.path.exists(scaler_path) and not fit_scaler:
        scaler = joblib.load(scaler_path)

    BYTES = np.maximum(df["BYTES"].values.astype(np.float32), 0)
    BYTES_REV = np.maximum(df["BYTES_REV"].values.astype(np.float32), 0)
    PACKETS = np.maximum(df["PACKETS"].values.astype(np.float32), 1)
    PACKETS_REV = np.maximum(df["PACKETS_REV"].values.astype(np.float32), 1)
    DURATION = np.maximum(df["DURATION"].values.astype(np.float32), 0)

    PPI_LEN = np.maximum(df["PPI_LEN"].values.astype(np.float32), 0) if "PPI_LEN" in df.columns else np.zeros(len(df), dtype=np.float32)
    PPI_DURATION = np.maximum(df["PPI_DURATION"].values.astype(np.float32), 0) if "PPI_DURATION" in df.columns else np.zeros(len(df), dtype=np.float32)
    PPI_ROUNDTRIPS = np.maximum(df["PPI_ROUNDTRIPS"].values.astype(np.float32), 0) if "PPI_ROUNDTRIPS" in df.columns else np.zeros(len(df), dtype=np.float32)

    bytes_per_pkt = BYTES / PACKETS
    bytes_per_pkt_rev = BYTES_REV / PACKETS_REV
    # The stored training matrices (results/processed/*.npz) use the REVERSE ratio: its distribution
    # matches log1p(BYTES_REV / (BYTES + 1)), not log1p(BYTES / (BYTES_REV + 1)) (checked in
    # scripts/refit_scaler.py). Kept identical to what the saved RF/MLP were trained on.
    byte_ratio = BYTES_REV / (BYTES + 1.0)

    X_unscaled = np.column_stack([
        np.log1p(BYTES),
        np.log1p(BYTES_REV),
        np.log1p(PACKETS),
        np.log1p(PACKETS_REV),
        np.log1p(DURATION),
        np.log1p(PPI_LEN),
        np.log1p(PPI_DURATION),
        np.log1p(PPI_ROUNDTRIPS),
        np.log1p(bytes_per_pkt),
        np.log1p(bytes_per_pkt_rev),
        np.log1p(byte_ratio)
    ]).astype(np.float32)

    if fit_scaler:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_unscaled).astype(np.float32)
        return X_scaled, scaler
    elif scaler is not None:
        X_scaled = scaler.transform(X_unscaled).astype(np.float32)
        return X_scaled, scaler

    return X_unscaled.astype(np.float32), None


def build_cnn_tensor(
    ppi_sequences: list,
    ppi_config_path: str = "artifacts/ppi_config.json",
    seq_len: int = 30,
    size_divisor: float = 1500.0
) -> np.ndarray:
    """
    Ham PPI paket dizilimlerini (N, 3, 30) boyutlu tensor matrisine donusturur.
    Kanal sirasi: [ipt (log1p ms), direction, size / 1500].
    """
    if os.path.exists(ppi_config_path):
        with open(ppi_config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            seq_len = cfg.get("seq_len", seq_len)
            size_divisor = float(cfg.get("size_divisor", size_divisor))

    N = len(ppi_sequences)
    X_ppi = np.zeros((N, 3, seq_len), dtype=np.float32)

    for i, ppi in enumerate(ppi_sequences):
        if ppi is None or not isinstance(ppi, (list, tuple, np.ndarray)) or len(ppi) == 0:
            continue

        ipts = ppi[0] if len(ppi) > 0 else []
        dirs = ppi[1] if len(ppi) > 1 else []
        sizes = ppi[2] if len(ppi) > 2 else []

        length = min(len(ipts), seq_len)
        if length > 0:
            ipt_arr = np.array(ipts[:length], dtype=np.float32)
            dir_arr = np.array(dirs[:length], dtype=np.float32)
            size_arr = np.array(sizes[:length], dtype=np.float32)

            X_ppi[i, 0, :length] = np.log1p(np.maximum(ipt_arr, 0))
            X_ppi[i, 1, :length] = dir_arr
            X_ppi[i, 2, :length] = size_arr / size_divisor

    return X_ppi


def preprocess_all(config_path: str = "config.yaml") -> None:
    """
    Ham veri kumesini okur, olceklendirmeyi yalnizca train verisinde fit eder
    ve tum processed npz dosyalarini olusturur.
    """
    raw_dir = "data/raw"
    processed_dir = "results/processed"

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            raw_dir = config.get("preprocessing", {}).get("raw_dir", raw_dir)
            processed_dir = config.get("preprocessing", {}).get("processed_dir", processed_dir)

    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    print("Ham veri kümeleri okunuyor...")
    train_pkl = os.path.join(raw_dir, "train.pkl")
    val_pkl = os.path.join(raw_dir, "val.pkl")
    test_pkl = os.path.join(raw_dir, "test.pkl")

    if not os.path.exists(train_pkl):
        print(f"Bilgi: {train_pkl} yerelde bulunamadı, mevcut işlenmiş veriler kullanılıyor.")
        return

    train_df = pd.read_pickle(train_pkl)
    val_df = pd.read_pickle(val_pkl)
    test_df = pd.read_pickle(test_pkl)

    # Olceklendirme yalnizca train verisi uzerinde fit edilir
    X_train_flow, scaler = build_flow_vector(train_df, fit_scaler=True)
    X_val_flow, _ = build_flow_vector(val_df, scaler=scaler)
    X_test_flow, _ = build_flow_vector(test_df, scaler=scaler)

    # Scaler yapitini kaydet
    joblib.dump(scaler, "artifacts/scaler.joblib")

    # PPI tensorlerini olustur
    X_train_ppi = build_cnn_tensor(train_df["PPI"].tolist())
    X_val_ppi = build_cnn_tensor(val_df["PPI"].tolist())
    X_test_ppi = build_cnn_tensor(test_df["PPI"].tolist())

    y_train = train_df["label"].values.astype(np.int64)
    y_val = val_df["label"].values.astype(np.int64)
    y_test = test_df["label"].values.astype(np.int64)

    np.savez_compressed(os.path.join(processed_dir, "train_data.npz"), X_flow=X_train_flow, X_ppi=X_train_ppi, y=y_train)
    np.savez_compressed(os.path.join(processed_dir, "val_data.npz"), X_flow=X_val_flow, X_ppi=X_val_ppi, y=y_val)
    np.savez_compressed(os.path.join(processed_dir, "test_data.npz"), X_flow=X_test_flow, X_ppi=X_test_ppi, y=y_test)

    print("✅ Ön işleme ve yapıt oluşturma tamamlandı.")


if __name__ == "__main__":
    preprocess_all()