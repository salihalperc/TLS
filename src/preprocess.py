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


def _flow_raw(df: pd.DataFrame) -> np.ndarray:
    """The 11 flow features BEFORE scaling (log1p transforms of build_flow_vector, no scaler)."""
    X, _ = build_flow_vector(df, scaler=None, scaler_path="__no_scaler__")
    return X


def _indices_sha256(indices: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(indices).tobytes()).hexdigest()


def _full_train_app_counts(ds, train_dates) -> Dict[str, int]:
    """Flows per app on ALL train dates (before subsampling), read from the datazoo database: the counts the
    min_train_samples_per_app filter is applied to."""
    import tables
    counts: Dict[str, int] = {}
    with tables.open_file(ds.database_path) as h:
        for d in train_dates:
            ids, n = np.unique(h.get_node(f"/flows/D{d}").col("APP"), return_counts=True)
            for i, c in zip(ids, n):
                name = ds._tables_app_enum[int(i)]
                counts[name] = counts.get(name, 0) + int(c)
    return dict(sorted(counts.items()))


def preprocess_all(config_path: str = "config.yaml") -> None:
    """
    Chronological, reproducible build of results/processed/ from cesnet-datazoo (src/data.py):
      {train,val,test}_data.npz: X_ppi (N,3,30), X_flow_raw (N,11, unscaled), X_flow (N,11, scaled), y (N,)
      meta.json:                 classes, class weights, split sizes and dates, per-split class counts, filter facts
      scaler.joblib:             StandardScaler fitted on train X_flow_raw ONLY
      label_map.json:            class index -> service name / description / provider / category (servicemap.csv)
    Every fitted quantity (scaler, class weights, label encoder) uses the train split only
    (checked by tests/test_fit_on_train.py). scaler.joblib and label_map.json are copied to artifacts/ together with
    the retrained models (scripts/update_manifest.py), so artifacts/ and models/ always belong to the same run.
    """
    import time
    from importlib.metadata import version
    from sklearn.preprocessing import StandardScaler
    from data import load_dataset

    t0 = time.time()
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    d = config["data"]
    processed_dir = config["preprocessing"]["processed_dir"]
    fig_dir = "results/figures"
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    train_df, val_df, test_df, ds = load_dataset(config_path)
    t_load = time.time() - t0
    K = int(ds.class_info.num_classes)
    names = list(ds.class_info.target_names[:K])       # target_names also lists "_unknown" at index K (unused:
    assert names == list(ds.class_info.known_apps)     # val/test unknown sizes are 0)
    print(f"loaded train {len(train_df):,} / val {len(val_df):,} / test {len(test_df):,} flows, {K} classes "
          f"in {t_load:.0f} s")

    # --- fitted on train only
    raw = {s: _flow_raw(df) for s, df in (("train", train_df), ("val", val_df), ("test", test_df))}
    scaler = StandardScaler().fit(raw["train"])
    y = {s: df["APP"].to_numpy().astype(np.int64) for s, df in (("train", train_df), ("val", val_df), ("test", test_df))}
    for s, v in y.items():
        assert v.min() >= 0 and v.max() < K, f"{s}: label outside the {K} known classes"
    counts = {s: np.bincount(v, minlength=K) for s, v in y.items()}
    if (counts["train"] == 0).any():
        raise ValueError(f"classes without train flows after subsampling: {[names[i] for i in np.where(counts['train'] == 0)[0]]}")
    w = 1.0 / np.sqrt(counts["train"].astype(np.float64))
    class_weights = (w / w.mean()).astype(np.float32)

    for s, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        X_ppi = build_cnn_tensor(list(df["PPI"]))
        X_flow = scaler.transform(raw[s]).astype(np.float32)
        np.savez_compressed(os.path.join(processed_dir, f"{s}_data.npz"), X_ppi=X_ppi, X_flow_raw=raw[s],
                            X_flow=X_flow, y=y[s])
    joblib.dump(scaler, os.path.join(processed_dir, "scaler.joblib"))

    # --- label map from datazoo's class info + servicemap.csv
    sm = pd.read_csv(ds.servicemap_path).set_index("Tag")
    ci = ds.class_info
    label_map = {str(i): {"service_name": n,
                          "service_description": str(sm.loc[n, "Service"]) if n in sm.index else None,
                          "provider": ci.provider_mapping[n] if ci.has_provider.get(n) else None,
                          "category_name": ci.categories_mapping.get(n)} for i, n in enumerate(names)}
    with open(os.path.join(processed_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    # --- rare-class facts
    full = _full_train_app_counts(ds, d["train_dates"])
    removed = {a: c for a, c in full.items() if a not in names}
    all_tags = [t for t in sm.index if isinstance(t, str)]
    meta = {
        "num_classes": K,
        "categories": names,                      # kept key name: list of class names, index = label
        "class_names": names,
        "class_weights": class_weights.tolist(),
        "class_weights_rule": "1/sqrt(train count after subsampling), normalised to mean 1 (train split only)",
        "flow_feature_dim": int(raw["train"].shape[1]),
        "ppi_shape": [3, int(config["preprocessing"]["ppi_max_len"])],
        "train_samples": int(len(y["train"])), "val_samples": int(len(y["val"])), "test_samples": int(len(y["test"])),
        "data_config": d,
        "test_dates": ds.time_periods[d["test_period_name"]],
        "datazoo_version": version("cesnet-datazoo"),
        "indices_sha256": {"train": _indices_sha256(ds.dataset_indices.train_indices),
                           "val": _indices_sha256(ds.dataset_indices.val_known_indices),
                           "test": _indices_sha256(ds.dataset_indices.test_known_indices)},
        "class_counts": {s: dict(zip(names, map(int, c))) for s, c in counts.items()},
        "full_train_counts_kept": {n: full.get(n, 0) for n in names},
        "removed_apps_full_train_counts": removed,
        "servicemap_tags_never_in_train": sorted(set(all_tags) - set(full)),
        "classes_under_500_train_after_subsampling": {names[i]: int(counts["train"][i])
                                                      for i in np.where(counts["train"] < 500)[0]},
        "zero_support": {s: [names[i] for i in np.where(counts[s] == 0)[0]] for s in ("val", "test")},
        "load_time_s": round(t_load, 1),
        "build_time_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(processed_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # --- EDA figures from the raw train split
    cont = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "DURATION", "PPI_LEN", "PPI_ROUNDTRIPS", "PPI_DURATION"]
    plot_eda_feature_histograms(train_df, cont, os.path.join(fig_dir, "eda_feature_histograms.png"))
    plot_eda_ppi_lengths(train_df, os.path.join(fig_dir, "eda_ppi_lengths.png"))
    print(f"wrote {processed_dir}/{{train,val,test}}_data.npz, meta.json, scaler.joblib, label_map.json "
          f"in {meta['build_time_s']:.0f} s; removed apps (< {d['min_train_samples_per_app']} on all train dates): "
          f"{removed}")


if __name__ == "__main__":
    preprocess_all()
