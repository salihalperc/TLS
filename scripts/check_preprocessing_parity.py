"""
scripts/check_preprocessing_parity.py
Checks that src/preprocess.py turns RAW cesnet-datazoo flows into exactly the tensors the saved models were
evaluated on (results/processed/test_data.npz), and writes the raw-input fixture used by tests/ and demo/.

Chronological build (config.yaml `data`, src/data.py): the datazoo test split is rebuilt with the SAME configuration
as src/preprocess.py, so raw row i IS stored row i (tests/test_fit_on_train.py checks the index hash and labels).
No row matching and no scaler recovery is needed: the scaler is the one fitted on train by src/preprocess.py
(artifacts/scaler.joblib == results/processed/scaler.joblib).

Checks on ALL stored test rows:
 1. labels: datazoo APP == stored y
 2. PPI: build_cnn_tensor(raw PPI) vs stored X_ppi, max abs diff per channel
 3. flow vector: build_flow_vector(raw stats, artifacts/scaler.joblib) vs stored X_flow, max abs diff
 4. model parity (CPU): models/cnn.pt on the rebuilt tensors vs the saved predictions of its tag
    (results/predictions/<tag>_preds.npz); models/mlp.pt on the rebuilt flow vectors vs mlp_seed<seed>_preds.npz
Fixture: results/fixtures/parity_500.npz = raw inputs of a seeded random sample of N_PARITY stored test rows
(seed = config.yaml data.random_state), same keys as before (stored_test_index, raw_ppi, raw_flow_stats,
raw_flow_stat_cols).
Does NOT write artifacts/ (scaler, ppi_config are not touched).
Outputs: results/fixtures/parity_500.npz, results/preprocessing_parity.json
Run: venv/bin/python scripts/check_preprocessing_parity.py      (loads datazoo; ~1-2 min)
"""
import importlib.util
import json
import os
import sys
import time

import joblib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, "src")
from data import load_config, make_dataset  # noqa: E402
from models import PacketCNN1D  # noqa: E402
from preprocess import _indices_sha256, build_cnn_tensor, build_flow_vector  # noqa: E402

N_PARITY = 500
RAW_STAT_COLS = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "DURATION", "PPI_LEN", "PPI_ROUNDTRIPS", "PPI_DURATION"]


def predict(net, X, bs=8192):
    with torch.no_grad():
        return torch.cat([net(torch.tensor(X[k:k + bs])).argmax(1) for k in range(0, len(X), bs)]).numpy()


def main():
    t0 = time.time()
    meta = json.load(open("results/processed/meta.json"))
    stored = np.load("results/processed/test_data.npz")
    ds = make_dataset()
    assert _indices_sha256(ds.dataset_indices.test_known_indices) == meta["indices_sha256"]["test"], \
        "datazoo test indices differ from the committed build"
    df = ds.get_test_df().reset_index(drop=True)
    t_load = time.time() - t0
    assert len(df) == len(stored["y"])
    out = {"method": "datazoo test split rebuilt with config.yaml (src/data.py); raw row i = stored row i",
           "n_rows": int(len(df)), "load_time_s": round(t_load, 1),
           "labels_identical": bool(np.array_equal(df["APP"].to_numpy(), stored["y"]))}

    # --- PPI and flow-vector parity on all rows ---
    Xp = build_cnn_tensor(list(df["PPI"]))
    scaler = joblib.load("artifacts/scaler.joblib")
    Xf, _ = build_flow_vector(df, scaler=scaler)
    out["ppi_parity"] = {"n_flows": int(len(df)), "max_abs_diff_per_channel": {
        n: float(np.abs(Xp[:, c] - stored["X_ppi"][:, c]).max()) for c, n in enumerate(["ipt", "direction", "size"])}}
    out["flow_parity"] = {"n_flows": int(len(df)), "max_abs_diff_vs_stored_X_flow": float(np.abs(Xf - stored["X_flow"]).max()),
                          "scaler": "artifacts/scaler.joblib (fitted on train by src/preprocess.py)"}

    # --- model parity (CPU inference vs predictions saved by the training run) ---
    ck = torch.load("models/cnn.pt", map_location="cpu")
    cfg = ck["config"]
    cnn = PacketCNN1D(cfg["in_channels"], cfg["num_classes"]); cnn.load_state_dict(ck["state_dict"]); cnn.eval()
    saved_cnn = np.load(f"results/predictions/{cfg['tag']}_preds.npz")["y_test_pred"]
    pc = predict(cnn, Xp)
    cnn_device = json.load(open(f"results/predictions/{cfg['tag']}_metrics.json"))["device"]
    mk = torch.load("models/mlp.pt", map_location="cpu")
    mc = mk["config"]
    spec = importlib.util.spec_from_file_location("umf", "src/update_mlp_final.py")
    umf = importlib.util.module_from_spec(spec); spec.loader.exec_module(umf)
    mlp = umf.FlowMLPFinal(mc["in_features"], mc["num_classes"], mc["hidden_dims"]); mlp.load_state_dict(mk["state_dict"]); mlp.eval()
    saved_mlp = np.load(f"results/predictions/mlp_seed{mc['seed']}_preds.npz")["y_test_pred"]
    pm = predict(mlp, Xf.astype(np.float32))
    out["model_parity"] = {
        "cnn_model": f"models/cnn.pt (tag {cfg['tag']}, trained on {cnn_device})",
        "cnn_pred_agreement": float((pc == saved_cnn).mean()),
        "cnn_rows_differing": np.where(pc != saved_cnn)[0].tolist(),
        "mlp_model": f"models/mlp.pt (seed {mc['seed']})",
        "mlp_pred_agreement": float((pm == saved_mlp).mean()),
        "mlp_rows_differing": np.where(pm != saved_mlp)[0].tolist(),
        "note": "CPU inference vs predictions saved during training (device in results/predictions/*_metrics.json)",
    }

    # --- fixture: raw inputs of a seeded random sample of stored rows ---
    rng = np.random.default_rng(load_config()["data"]["random_state"])
    idx = np.sort(rng.choice(len(df), N_PARITY, replace=False))
    os.makedirs("results/fixtures", exist_ok=True)
    np.savez_compressed("results/fixtures/parity_500.npz", stored_test_index=idx,
                        raw_ppi=np.stack(df["PPI"].values[idx]).astype(np.float64),
                        raw_flow_stats=df.iloc[idx][RAW_STAT_COLS].values.astype(np.float64),
                        raw_flow_stat_cols=np.array(RAW_STAT_COLS))
    out["fixture"] = {"path": "results/fixtures/parity_500.npz", "n": N_PARITY,
                      "selection": "numpy default_rng(config.yaml data.random_state).choice, sorted",
                      "cnn_agreement_on_fixture": float((pc[idx] == saved_cnn[idx]).mean()),
                      "mlp_agreement_on_fixture": float((pm[idx] == saved_mlp[idx]).mean())}
    out["total_time_s"] = round(time.time() - t0, 1)
    json.dump(out, open("results/preprocessing_parity.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
