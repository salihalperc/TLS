"""
tests/test_artifacts.py
Reloads the frozen artifacts and saved models and checks them against the saved predictions.

- label_map.json: 183 entries with real service names
- scaler.joblib: a real fitted StandardScaler (not identity), 11 features
- manifest.json: SHA-256 of every listed file matches the file on disk
- models/cnn.pt: rebuilt PacketCNN1D, CPU predictions on the full test set vs
  results/predictions/cnn_seed1_retrain_preds.npz (written by the same training run, on MPS)
- models/mlp.pt: rebuilt final MLP, CPU predictions vs results/predictions/mlp_seed1_preds.npz
- models/rf.joblib: identical to rf_refit_preds.npz, >= 99.5 % agreement with the original rf_preds.npz
- preprocessing parity (results/fixtures/parity_500.npz): raw datazoo PPI / flow stats of 500 test flows
  -> build_cnn_tensor / build_flow_vector + scaler == stored tensors, and saved CNN / MLP predictions match
Run: venv/bin/python -m pytest tests/  or  venv/bin/python tests/test_artifacts.py
"""
import os
import sys
import json
import hashlib
import importlib.util

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from models import PacketCNN1D  # noqa: E402

PRED = "results/predictions"
# MPS (training) vs CPU (test) floating-point differences can flip near-tied argmax decisions.
MIN_AGREEMENT_CROSS_DEVICE = 0.999
MAX_F1_DIFF_CROSS_DEVICE = 1e-3


class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:  # running under pytest
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def _need(*paths):
    """Skip (never pass) when a git-ignored large file is absent; README "Large files" says how to get it."""
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        _skip(f"missing (git-ignored, see README 'Large files'): {', '.join(missing)}")


def _test_data():
    return np.load("results/processed/test_data.npz")


def test_label_map():
    lm = json.load(open("artifacts/label_map.json"))
    assert len(lm) == 183
    assert not any(v["service_name"].startswith("Service_") for v in lm.values())
    assert len({v["service_name"] for v in lm.values()}) == 183


def test_scaler_is_fitted_not_identity():
    sc = joblib.load("artifacts/scaler.joblib")
    assert sc.mean_.shape == (11,) == sc.scale_.shape
    assert not np.allclose(sc.mean_, 0), "scaler mean is all 0 (fitted on already-scaled data)"
    assert not np.allclose(sc.scale_, 1), "scaler scale is all 1 (fitted on already-scaled data)"


def test_manifest_hashes():
    m = json.load(open("models/manifest.json"))
    assert m["num_classes"] == 183 and m["test_period"] == "W-2021-41"
    missing = []
    for fname, h in m["artifact_sha256_hashes"].items():
        path = fname if os.path.sep in fname else os.path.join("artifacts", fname)
        if not os.path.exists(path):
            missing.append(path)
            continue
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == h, f"hash mismatch: {path}"
    if missing:
        _skip(f"hashes of all present files match; not checked (git-ignored, see README): {', '.join(missing)}")


def test_cnn_reload_matches_saved_predictions():
    ckpt = torch.load("models/cnn.pt", map_location="cpu")
    assert "state_dict" in ckpt, "models/cnn.pt has no weights"
    cfg = ckpt["config"]
    _need(f"{PRED}/{cfg['tag']}_preds.npz")
    net = PacketCNN1D(in_channels=cfg["in_channels"], num_classes=cfg["num_classes"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    X = torch.tensor(_test_data()["X_ppi"], dtype=torch.float32)
    with torch.no_grad():
        pred = torch.cat([net(X[i:i + 8192]).argmax(1) for i in range(0, len(X), 8192)]).numpy()
    saved = np.load(f"{PRED}/{cfg['tag']}_preds.npz")
    agree = float((pred == saved["y_test_pred"]).mean())
    f1_new = f1_score(saved["y_test_true"], pred, average="macro")
    f1_saved = f1_score(saved["y_test_true"], saved["y_test_pred"], average="macro")
    print(f"CNN: agreement {agree:.6f}, macro-F1 reloaded {f1_new:.6f} vs saved {f1_saved:.6f}")
    assert agree >= MIN_AGREEMENT_CROSS_DEVICE
    assert abs(f1_new - f1_saved) <= MAX_F1_DIFF_CROSS_DEVICE


def test_mlp_reload_matches_saved_predictions():
    ckpt = torch.load("models/mlp.pt", map_location="cpu")
    assert "state_dict" in ckpt, "models/mlp.pt has no weights"
    spec = importlib.util.spec_from_file_location("umf", "src/update_mlp_final.py")
    umf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(umf)
    cfg = ckpt["config"]
    _need(f"{PRED}/mlp_seed{cfg['seed']}_preds.npz")
    net = umf.FlowMLPFinal(cfg["in_features"], cfg["num_classes"], cfg["hidden_dims"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(_test_data()["X_flow"], dtype=torch.float32)).argmax(1).numpy()
    saved = np.load(f"{PRED}/mlp_seed{cfg['seed']}_preds.npz")
    agree = float((pred == saved["y_test_pred"]).mean())
    print(f"MLP: agreement {agree:.6f}")
    assert agree >= MIN_AGREEMENT_CROSS_DEVICE
    assert abs(f1_score(saved["y_test_true"], pred, average="macro")
               - f1_score(saved["y_test_true"], saved["y_test_pred"], average="macro")) <= MAX_F1_DIFF_CROSS_DEVICE


def test_rf_reload_matches_saved_predictions():
    """models/rf.joblib is a deterministic re-fit (scripts/rf_train_eval.py): it must reproduce its own saved
    predictions exactly; the ORIGINAL run (rf_preds.npz, the numbers in the report) is not bit-reproducible."""
    if not os.path.exists("models/rf.joblib"):
        _skip("models/rf.joblib missing (1.2 GB, git-ignored): regenerate with venv/bin/python scripts/rf_train_eval.py")
    _need(f"{PRED}/rf_preds.npz")
    rf = joblib.load("models/rf.joblib")  # ~1.2 GB, takes a while
    pred = rf.predict(_test_data()["X_flow"].astype(np.float32))
    assert (pred == np.load(f"{PRED}/rf_refit_preds.npz")["y_test_pred"]).all()
    agree_orig = float((pred == np.load(f"{PRED}/rf_preds.npz")["y_test_pred"]).mean())
    print(f"RF: identical to rf_refit_preds; agreement with original rf_preds {agree_orig:.5f}")
    assert agree_orig >= 0.995


# ---- preprocessing parity: raw datazoo inputs of 500 matched test flows -> stored model inputs ----
FIXTURE = "results/fixtures/parity_500.npz"


def _fixture():
    if not os.path.exists(FIXTURE):
        _skip(f"{FIXTURE} missing: run scripts/check_preprocessing_parity.py")
    return np.load(FIXTURE)


def test_ppi_parity_and_cnn_predictions():
    from preprocess import build_cnn_tensor
    fx = _fixture()
    idx = fx["stored_test_index"]
    rebuilt = build_cnn_tensor(list(fx["raw_ppi"]))
    stored = _test_data()["X_ppi"][idx]
    for c, n in enumerate(["ipt", "direction", "size"]):
        d = float(np.abs(rebuilt[:, c] - stored[:, c]).max())
        print(f"PPI {n}: max abs diff {d:.2e}")
        assert d < 1e-6, f"PPI channel {n} differs: {d}"
    ckpt = torch.load("models/cnn.pt", map_location="cpu")
    net = PacketCNN1D(3, ckpt["config"]["num_classes"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(rebuilt)).argmax(1).numpy()
    print("PPI parity: OK (all three channels); next: CNN predictions vs saved seed-1 predictions")
    _need(f"{PRED}/cnn_seed1_preds.npz")
    saved = np.load(f"{PRED}/cnn_seed1_preds.npz")["y_test_pred"][idx]
    assert (pred == saved).all(), f"CNN agreement {(pred == saved).mean():.4f}"


def test_flow_parity_and_mlp_predictions():
    import pandas as pd
    from preprocess import build_flow_vector
    fx = _fixture()
    idx = fx["stored_test_index"]
    df = pd.DataFrame(fx["raw_flow_stats"], columns=[str(c) for c in fx["raw_flow_stat_cols"]])
    rebuilt, _ = build_flow_vector(df, scaler=joblib.load("artifacts/scaler.joblib"))
    d = float(np.abs(rebuilt - _test_data()["X_flow"][idx]).max())
    print(f"flow vector: max abs diff {d:.2e}")
    assert d < 1e-5
    ckpt = torch.load("models/mlp.pt", map_location="cpu")
    spec = importlib.util.spec_from_file_location("umf", "src/update_mlp_final.py")
    umf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(umf)
    net = umf.FlowMLPFinal(11, 183, ckpt["config"]["hidden_dims"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(rebuilt)).argmax(1).numpy()
    assert (pred == np.load(f"{PRED}/mlp_seed1_preds.npz")["y_test_pred"][idx]).all()


if __name__ == "__main__":
    failed = 0
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        try:
            fn(); print(f"PASS {name}")
        except Skip as e:
            print(f"SKIP {name}: {e}")
        except Exception as e:
            failed += 1; print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
