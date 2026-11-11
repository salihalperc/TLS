"""
tests/test_fit_on_train.py
The chronological data pipeline (src/data.py, src/preprocess.py) fits everything on the TRAIN split only and is
reproducible from config.yaml:
- split dates: train < validation < test, no shared date; sizes as in config.yaml
- scaler.joblib == StandardScaler fitted on train X_flow_raw only (and != a fit that sees val/test rows)
- X_flow == scaler.transform(X_flow_raw) in every split
- class weights == 1/sqrt(train class counts), mean 1 (and != weights from val/test counts)
- class filter: every kept class has >= min_train_samples_per_app flows on all train dates, every removed app fewer
- with the dataset present (data/, git-ignored): datazoo rebuilds the same indices (sha256 in meta.json), the same
  class list (label encoder from train apps), and the same test arrays row by row; otherwise these SKIP
Run: venv/bin/python tests/test_fit_on_train.py
"""
import json
import os
import sys
import unittest

import joblib
import numpy as np
import yaml
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

P = "results/processed"
CFG = yaml.safe_load(open("config.yaml"))
D = CFG["data"]
META = json.load(open(f"{P}/meta.json"))
_cache = {}


def _split(s):
    if s not in _cache:
        _cache[s] = np.load(f"{P}/{s}_data.npz")
    return _cache[s]


def _need_dataset():
    db = os.path.join(D["dataset_dir"], D["size"])
    if not os.path.isdir(db):
        raise unittest.SkipTest(f"{db} missing (git-ignored raw dataset; venv/bin/python src/data.py downloads it)")


def test_split_dates_are_chronological_and_disjoint():
    tr, va, te = D["train_dates"], D["val_dates"], META["test_dates"]
    assert max(tr) < min(va) and max(va) < min(te), (tr, va, te)
    assert not (set(tr) & set(va) or set(va) & set(te) or set(tr) & set(te))
    assert va == ["20211010"] and te[0] == "20211011" and te[-1] == "20211017"


def test_sizes_match_config():
    for s, key in (("train", "train_size"), ("val", "val_known_size"), ("test", "test_known_size")):
        n = len(_split(s)["y"])
        assert n == D[key] == META[f"{s}_samples"], (s, n, D[key])


def test_scaler_fitted_on_train_only():
    sc = joblib.load(f"{P}/scaler.joblib")
    raw = {s: _split(s)["X_flow_raw"] for s in ("train", "val", "test")}
    ref = StandardScaler().fit(raw["train"])
    assert sc.n_samples_seen_ == len(raw["train"])
    assert np.allclose(sc.mean_, ref.mean_, rtol=0, atol=1e-9) and np.allclose(sc.scale_, ref.scale_, rtol=0, atol=1e-9)
    leaky = StandardScaler().fit(np.concatenate([raw["train"], raw["val"], raw["test"]]))
    assert not np.allclose(sc.mean_, leaky.mean_, rtol=0, atol=1e-6), "scaler equals a fit including val/test"
    for s in raw:
        diff = float(np.abs(sc.transform(raw[s]).astype(np.float32) - _split(s)["X_flow"]).max())
        assert diff == 0.0, f"{s}: X_flow != scaler.transform(X_flow_raw), max diff {diff}"


def test_class_weights_from_train_counts_only():
    K = META["num_classes"]
    w = np.array(META["class_weights"], dtype=np.float64)

    def rule(y):
        c = np.bincount(y, minlength=K).astype(np.float64)
        v = 1.0 / np.sqrt(np.maximum(c, 1))
        return v / v.mean()

    assert np.allclose(w, rule(_split("train")["y"]), atol=1e-6)
    assert not np.allclose(w, rule(_split("test")["y"]), atol=1e-3)
    assert not np.allclose(w, rule(np.concatenate([_split(s)["y"] for s in ("train", "val", "test")])), atol=1e-3)


def test_class_filter_uses_full_train_dates():
    thr = D["min_train_samples_per_app"]
    kept, removed = META["full_train_counts_kept"], META["removed_apps_full_train_counts"]
    assert len(kept) == META["num_classes"] and all(c >= thr for c in kept.values())
    assert all(c < thr for c in removed.values())
    for s in ("train", "val", "test"):
        y = _split(s)["y"]
        assert y.min() >= 0 and y.max() < META["num_classes"]


def test_datazoo_rebuild_is_identical():
    _need_dataset()
    from data import make_dataset
    from preprocess import _flow_raw, _indices_sha256, build_cnn_tensor
    ds = make_dataset()
    idx = ds.dataset_indices
    got = {"train": _indices_sha256(idx.train_indices), "val": _indices_sha256(idx.val_known_indices),
           "test": _indices_sha256(idx.test_known_indices)}
    assert got == META["indices_sha256"], "datazoo indices differ from the committed build"
    K = int(ds.class_info.num_classes)
    assert list(ds.class_info.target_names[:K]) == META["class_names"]
    te = ds.get_test_df()
    st = _split("test")
    assert np.array_equal(te["APP"].to_numpy(), st["y"])
    assert np.array_equal(build_cnn_tensor(list(te["PPI"])), st["X_ppi"])
    assert np.array_equal(_flow_raw(te), st["X_flow_raw"])


if __name__ == "__main__":
    failed = skipped = 0
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        try:
            fn(); print(f"PASS {name}")
        except unittest.SkipTest as e:
            skipped += 1; print(f"SKIP {name}: {e}")
        except Exception as e:
            failed += 1; print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed - skipped}/{len(tests)} passed" + (f", {skipped} skipped" if skipped else ""))
    sys.exit(1 if failed else 0)
