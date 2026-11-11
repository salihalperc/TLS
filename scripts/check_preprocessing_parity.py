"""
scripts/check_preprocessing_parity.py
Checks that src/preprocess.py turns RAW cesnet-datazoo flows into exactly the tensors the saved models
were trained/evaluated on (results/processed/test_data.npz), and freezes the verified transforms.

Problem: the code that subsampled our 200,000 test flows is missing, so stored rows have no raw-row id.
Method:
 1. Load a 600,000-flow datazoo sample of W-2021-41 (expected overlap with our 200k ~ 600k/4.82M).
 2. Row correspondence: a stored row matches a raw flow if ALL 3x30 PPI values agree after inverting the
    hypothesised transform (ipt_ms = round(expm1(ipt)), direction, size = round(size*1500)). Only unique
    matches are kept. If the transform were wrong, (almost) no rows would match.
 3. Independent confirmation with the 11 flow statistics (not derived from PPI): stored X_flow must be an
    affine function (= the original StandardScaler) of the unscaled features rebuilt from raw stats.
    The affine map is fitted robustly; it recovers the original scaler mean/scale.
 4. PPI parity on 500 matched flows: build_cnn_tensor(raw) vs stored X_ppi, max abs diff per channel.
 5. Model parity: saved CNN (models/cnn.pt) on rebuilt tensors vs saved seed-1 test predictions; saved MLP
    (models/mlp.pt) on rebuilt+scaled flow vectors vs saved seed-1 MLP test predictions.
Outputs: artifacts/scaler.joblib (recovered original scaler), artifacts/ppi_config.json,
         results/fixtures/parity_500.npz (raw inputs of 500 matched flows, used by tests/),
         results/preprocessing_parity.json
"""
import os
import sys
import json
import collections
import importlib.util

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, "src")
from preprocess import build_flow_vector, build_cnn_tensor  # noqa: E402
from models import PacketCNN1D  # noqa: E402

N_PARITY = 500
RAW_STAT_COLS = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "DURATION", "PPI_LEN", "PPI_ROUNDTRIPS", "PPI_DURATION"]


def load_raw_test(n):
    from cesnet_datazoo.datasets import CESNET_TLS22
    from cesnet_datazoo.config import DatasetConfig, AppSelection
    ds = CESNET_TLS22(data_root="data/CESNET-TLS22", size="XS", silent=True)
    ds.set_dataset_config_and_initialize(DatasetConfig(
        dataset=ds, apps_selection=AppSelection.ALL_KNOWN, train_period_name="W-2021-40",
        test_period_name="W-2021-41", train_size=1000, test_known_size=n, min_train_samples_per_app=500,
        need_val_set=False, train_workers=0, test_workers=0))  # workers=0: spawn-based workers hang here
    return ds.get_test_df().reset_index(drop=True), ds


def match_rows(X_ppi_stored, P_raw):
    key = lambda ipt, d, s: np.concatenate([np.rint(ipt), np.rint(d), np.rint(s)]).astype(np.int64).tobytes()
    index = collections.defaultdict(list)
    for i in range(len(P_raw)):
        index[key(P_raw[i, 0], P_raw[i, 1], P_raw[i, 2])].append(i)
    ipt_ms = np.expm1(X_ppi_stored[:, 0, :].astype(np.float64))
    pairs, ambiguous = [], 0
    for j in range(len(X_ppi_stored)):
        c = index.get(key(ipt_ms[j], X_ppi_stored[j, 1], X_ppi_stored[j, 2].astype(np.float64) * 1500))
        if c and len(c) == 1:
            pairs.append((j, c[0]))
        elif c:
            ambiguous += 1
    return np.array(pairs), ambiguous


def robust_affine(U, F):
    """Per-column F = a*U + b, iteratively refitted on rows consistent on all columns."""
    keep = np.ones(len(U), bool)
    for thr in [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5]:
        coef, R = [], np.zeros_like(F)
        for c in range(U.shape[1]):
            a, b = np.linalg.lstsq(np.c_[U[keep, c], np.ones(keep.sum())], F[keep, c], rcond=None)[0]
            coef.append((a, b)); R[:, c] = np.abs(U[:, c] * a + b - F[:, c])
        keep = (R < thr).all(1)
    return np.array(coef), keep, R


def main():
    stored = np.load("results/processed/test_data.npz")
    Xp_st, Xf_st = stored["X_ppi"], stored["X_flow"]
    df, ds = load_raw_test(600000)
    P_raw = np.stack(df["PPI"].values).astype(np.float64)

    pairs, ambiguous = match_rows(Xp_st, P_raw)
    # full W-2021-41 size (ds.known_app_counts here only reflects the 600k sample)
    full_test = int(json.load(open("results/verified_numbers.json"))["datazoo"]["full_split_sizes"]["Test"])
    out = {"raw_sample_size": len(df), "stored_test_rows": len(Xp_st), "unique_full_ppi_matches": int(len(pairs)),
           "ambiguous_matches": ambiguous,
           "expected_overlap_if_random": float(len(df) / full_test * len(Xp_st)),
           "datazoo_full_test_size": full_test}

    # --- flow statistics: independent confirmation + recover original scaler ---
    U, _ = build_flow_vector(df.iloc[pairs[:, 1]], scaler=None, scaler_path="__none__")
    coef, consistent, R = robust_affine(U.astype(np.float64), Xf_st[pairs[:, 0]].astype(np.float64))
    feature_order = json.load(open("artifacts/feature_order.json"))
    sc = StandardScaler()
    sc.mean_ = -coef[:, 1] / coef[:, 0]
    sc.scale_ = 1 / coef[:, 0]
    sc.var_ = sc.scale_ ** 2
    sc.n_features_in_ = 11
    sc.n_samples_seen_ = len(stored["y"])  # placeholder: the original fit rows are unknown
    joblib.dump(sc, "artifacts/scaler.joblib")
    out["flow_stats"] = {
        "rows_consistent_all_11_features_resid_lt_1e-5": int(consistent.sum()),
        "share_consistent": float(consistent.mean()),
        "per_feature_share_consistent": dict(zip(feature_order, map(float, (R < 1e-5).mean(0)))),
        "recovered_scaler_mean": dict(zip(feature_order, map(float, sc.mean_))),
        "recovered_scaler_scale": dict(zip(feature_order, map(float, sc.scale_))),
        "note": "inconsistent rows differ only in BYTES/PACKETS/DURATION-based columns; PPI_* columns are 100% "
                "consistent. Likely distinct flow records with identical first-30-packet PPI (not verified).",
    }

    # --- PPI parity on N_PARITY matched, flow-consistent rows ---
    sel = np.where(consistent)[0][:N_PARITY]
    j_st, i_raw = pairs[sel, 0], pairs[sel, 1]
    Xp_new = build_cnn_tensor([P_raw[i] for i in i_raw])
    diffs = {n: float(np.abs(Xp_new[:, c] - Xp_st[j_st, c]).max()) for c, n in enumerate(["ipt", "direction", "size"])}
    Xp_all = build_cnn_tensor([P_raw[i] for i in pairs[:, 1]])
    out["ppi_parity"] = {"n_flows": int(len(sel)), "max_abs_diff_per_channel": diffs,
                         "all_matched_rows_max_abs_diff": float(np.abs(Xp_all - Xp_st[pairs[:, 0]]).max())}

    # --- model parity ---
    ck = torch.load("models/cnn.pt", map_location="cpu")
    cnn = PacketCNN1D(3, ck["config"]["num_classes"]); cnn.load_state_dict(ck["state_dict"]); cnn.eval()
    saved_cnn = np.load("results/predictions/cnn_seed1_preds.npz")["y_test_pred"]
    with torch.no_grad():
        p500 = cnn(torch.tensor(Xp_new)).argmax(1).numpy()
        pall = torch.cat([cnn(torch.tensor(Xp_all[k:k + 8192])).argmax(1) for k in range(0, len(Xp_all), 8192)]).numpy()
    Xf_new, _ = build_flow_vector(df.iloc[i_raw], scaler=sc)
    mk = torch.load("models/mlp.pt", map_location="cpu")
    spec = importlib.util.spec_from_file_location("umf", "src/update_mlp_final.py")
    umf = importlib.util.module_from_spec(spec); spec.loader.exec_module(umf)
    mlp = umf.FlowMLPFinal(11, 183, mk["config"]["hidden_dims"]); mlp.load_state_dict(mk["state_dict"]); mlp.eval()
    with torch.no_grad():
        m500 = mlp(torch.tensor(Xf_new)).argmax(1).numpy()
    saved_mlp = np.load(f"results/predictions/mlp_seed{mk['config']['seed']}_preds.npz")["y_test_pred"]
    out["model_parity"] = {
        "cnn_500_pred_agreement": float((p500 == saved_cnn[j_st]).mean()),
        "cnn_all_matched_pred_agreement": float((pall == saved_cnn[pairs[:, 0]]).mean()),
        "cnn_all_matched_n": int(len(pairs)),
        "flow_500_max_abs_diff_vs_stored_X_flow": float(np.abs(Xf_new - Xf_st[j_st]).max()),
        "mlp_500_pred_agreement": float((m500 == saved_mlp[j_st]).mean()),
    }

    # --- fixture for tests (raw inputs of the 500 flows + stored row ids) ---
    os.makedirs("results/fixtures", exist_ok=True)
    np.savez_compressed("results/fixtures/parity_500.npz", stored_test_index=j_st, raw_ppi=P_raw[i_raw],
                        raw_flow_stats=df.iloc[i_raw][RAW_STAT_COLS].values.astype(np.float64),
                        raw_flow_stat_cols=np.array(RAW_STAT_COLS))

    # --- freeze the verified PPI transform ---
    ppi_cfg = json.load(open("artifacts/ppi_config.json"))
    ppi_cfg.update({
        "seq_len": 30, "channel_order": ["ipt", "direction", "size"],
        "ipt_unit": "ms", "ipt_transform": "log1p", "ipt_negative_values": "clipped to 0 before log1p",
        "direction_values": {"client_to_server": 1, "server_to_client": -1, "padding": 0},
        "size_unit": "bytes (TCP payload)", "size_divisor": 1500, "size_clipping": None,
        "packet_selection": "datazoo PPI as delivered (first 30 payload packets); no extra filtering",
        "padding_value": 0.0, "truncation": "first seq_len packets", "clipping_bounds": None,
        "dtype": "float32",
        "verified_by": "scripts/check_preprocessing_parity.py -> results/preprocessing_parity.json",
    })
    json.dump(ppi_cfg, open("artifacts/ppi_config.json", "w"), indent=2)

    json.dump(out, open("results/preprocessing_parity.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
