"""
src/data.py
CESNET-TLS22 loading with cesnet-datazoo 0.2.0, chronological split (config.yaml `data`):
  train      = data.train_dates (W-2021-40 Mon-Sat)            -> seeded subset of data.train_size flows
  validation = data.val_dates   (Sun 2021-10-10, VALIDATION_DATES) -> seeded subset of data.val_known_size flows
  test       = data.test_period_name (W-2021-41)                 -> seeded subset of data.test_known_size flows
Apps with fewer than data.min_train_samples_per_app flows on all train dates (counted by datazoo BEFORE subsampling)
are disabled in every split. The label encoder is built by datazoo from the train apps only.
Raw values are returned (no datazoo scaling: ppi_transform / flowstats_transform are None); all fitting happens in
src/preprocess.py on the train split.

Run: venv/bin/python src/data.py        (prints the split summary; downloads the dataset on first use)
"""
from typing import List, Optional, Tuple

import pandas as pd
import yaml
from cesnet_datazoo.config import AppSelection, DatasetConfig, ValidationApproach
from cesnet_datazoo.datasets import CESNET_TLS22


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_dataset(config_path: str = "config.yaml", test_dates: Optional[List[str]] = None,
                 test_period_name: Optional[str] = None, test_known_size=None, need_val_set: bool = True):
    """Initialised datazoo dataset. test_dates / test_period_name / test_known_size override the test split
    (used by scripts/eval_cnn_per_day.py); train/validation settings are always the ones from config.yaml, so the
    known apps and the label encoder are identical in every call."""
    d = load_config(config_path)["data"]
    ds = CESNET_TLS22(data_root=d["dataset_dir"], size=d["size"], silent=True)
    test_kw = {"test_period_name": test_period_name or d["test_period_name"]}
    if test_dates is not None:
        test_kw["test_dates"] = list(test_dates)
    # datazoo rejects validation settings when no validation set is requested; known apps / the encoder depend on
    # the train dates only, so they are unchanged (scripts/eval_cnn_per_day.py asserts this)
    val_kw = dict(val_approach=ValidationApproach.VALIDATION_DATES, val_period_name=d["val_period_name"],
                  val_dates=list(d["val_dates"]), val_known_size=d["val_known_size"]) if need_val_set else {}
    cfg = DatasetConfig(
        dataset=ds,
        apps_selection={"ALL_KNOWN": AppSelection.ALL_KNOWN}[d["apps_selection"]],
        train_period_name=d["train_period_name"], train_dates=list(d["train_dates"]),
        need_val_set=need_val_set,
        train_size=d["train_size"],
        test_known_size=d["test_known_size"] if test_known_size is None else test_known_size,
        min_train_samples_per_app=d["min_train_samples_per_app"],
        random_state=d["random_state"],
        train_workers=0, val_workers=0, test_workers=0,    # datazoo spawn workers hang on macOS (docs/status.md)
        **test_kw, **val_kw,
    )
    ds.set_dataset_config_and_initialize(cfg)
    return ds


def load_dataset(config_path: str = "config.yaml") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object]:
    """(train_df, val_df, test_df, dataset). Columns: PPI (3 x 30 raw: ipt ms, direction, size), the 8 raw flow
    statistics, APP (int label = index into dataset.class_info.target_names)."""
    ds = make_dataset(config_path)
    return ds.get_train_df(), ds.get_val_df(), ds.get_test_df(), ds


def print_dataset_summary(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, ds=None) -> None:
    d = load_config()["data"]
    rows = [("Train", f"{d['train_period_name']} {d['train_dates'][0]}-{d['train_dates'][-1]}", train_df),
            ("Validation", f"{d['val_period_name']} {', '.join(d['val_dates'])}", val_df),
            ("Test", d["test_period_name"], test_df)]
    print(pd.DataFrame([{"Split": s, "Dates": dates, "Flows": len(df), "Classes present": df["APP"].nunique()}
                        for s, dates, df in rows]).to_string(index=False))
    if ds is not None:
        print(f"Known classes (label encoder, train apps only): {ds.class_info.num_classes}")


if __name__ == "__main__":
    tr, va, te, dataset = load_dataset()
    print_dataset_summary(tr, va, te, dataset)
