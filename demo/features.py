"""
demo/features.py
FlowRecord -> model inputs, using ONLY src/preprocess.py and the frozen artifacts/ (rules F0-F2).

- cnn_input(records): (N, 3, seq_len) float32 via src.preprocess.build_cnn_tensor + artifacts/ppi_config.json
- rf_input(records):  (N, 11) float32 via src.preprocess.build_flow_vector + artifacts/scaler.joblib;
                      column order = artifacts/feature_order.json (checked against the stored X_flow in tests)

Rule F0: both functions accept FlowRecord objects only. FlowRecord has no IP, port, SNI or label fields, so the
model input cannot depend on them. Passing a Flow or FlowMeta raises TypeError.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import build_cnn_tensor, build_flow_vector  # noqa: E402

from demo.flows import FlowRecord  # noqa: E402

ARTIFACTS = os.path.join(ROOT, "artifacts")
PPI_CONFIG_PATH = os.path.join(ARTIFACTS, "ppi_config.json")
SCALER_PATH = os.path.join(ARTIFACTS, "scaler.joblib")
FEATURE_ORDER_PATH = os.path.join(ARTIFACTS, "feature_order.json")

with open(PPI_CONFIG_PATH, "r", encoding="utf-8") as _f:
    PPI_CONFIG = json.load(_f)
with open(FEATURE_ORDER_PATH, "r", encoding="utf-8") as _f:
    FEATURE_ORDER = json.load(_f)
SEQ_LEN = int(PPI_CONFIG["seq_len"])

_scaler = None


def _scaler_once():
    global _scaler
    if _scaler is None:
        _scaler = joblib.load(SCALER_PATH)
    return _scaler


def _check(records: Sequence) -> None:
    for r in records:
        if type(r) is not FlowRecord:
            raise TypeError(f"feature builder accepts FlowRecord only (rule F0), got {type(r).__name__}")


def cnn_input(records: Sequence[FlowRecord]) -> np.ndarray:
    _check(records)
    X = build_cnn_tensor([r.ppi() for r in records], ppi_config_path=PPI_CONFIG_PATH)
    assert X.shape[1:] == (3, SEQ_LEN)
    return X


def rf_input(records: Sequence[FlowRecord]) -> np.ndarray:
    """Needs whole-flow counters, so only meaningful at flow end (design section 5)."""
    _check(records)
    df = pd.DataFrame({
        "BYTES": [r.bytes for r in records],
        "BYTES_REV": [r.bytes_rev for r in records],
        "PACKETS": [r.packets for r in records],
        "PACKETS_REV": [r.packets_rev for r in records],
        "DURATION": [r.duration_s for r in records],
        "PPI_LEN": [r.ppi_len for r in records],
        "PPI_DURATION": [r.get_ppi_duration_s() for r in records],
        "PPI_ROUNDTRIPS": [r.get_ppi_roundtrips() for r in records],
    })
    X, _ = build_flow_vector(df, scaler=_scaler_once())
    assert X.shape[1] == len(FEATURE_ORDER)
    return X
