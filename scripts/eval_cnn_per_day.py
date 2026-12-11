"""
scripts/eval_cnn_per_day.py
Week-to-week drift: evaluates the CNN seeds on each day of the test week (W-2021-41) separately.

For every day d in W-2021-41 (datazoo's predefined single-day period "d"), a seeded uniform subset of
data.per_day_test_size flows is loaded with the SAME train/validation configuration as the main build (src/data.py),
so the known classes and the label encoder are identical (checked). These per-day subsets are drawn independently of
the 200,000-flow weekly test sample and may overlap with it. Each CNN seed's checkpoint (models/cnn_seed{s}.pt) is run
on every day.

Writes results/cnn_per_day_test.json (per day: flows, classes present, per seed macro-F1 / accuracy / weighted F1,
mean and sample std over seeds) and results/predictions/cnn_per_day_preds.npz (labels only).
Run: venv/bin/python scripts/eval_cnn_per_day.py [--seeds 1 2 3]
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_config, make_dataset  # noqa: E402
from models import PacketCNN1D  # noqa: E402
from preprocess import build_cnn_tensor  # noqa: E402


def load_cnn(path, device):
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    net = PacketCNN1D(in_channels=cfg["in_channels"], num_classes=cfg["num_classes"])
    net.load_state_dict(ck["state_dict"])
    return net.to(device).eval(), cfg


def predict(net, X, device, bs=8192):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.from_numpy(X[i:i + bs]).to(device)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=load_config()["seeds"])
    args = ap.parse_args()
    cfg = load_config()
    d = cfg["data"]
    meta = json.load(open(os.path.join(cfg["preprocessing"]["processed_dir"], "meta.json")))
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    nets = {}
    for s in args.seeds:
        path = f"models/cnn_seed{s}.pt"
        if not os.path.exists(path):
            raise SystemExit(f"{path} missing: train it first (docs/training_commands.md)")
        nets[s], ccfg = load_cnn(path, device)
        assert ccfg["num_classes"] == meta["num_classes"]

    days = meta["test_dates"]
    res = {"created": dt.datetime.now().isoformat(timespec="seconds"), "device": str(device),
           "per_day_test_size": d["per_day_test_size"], "random_state": d["random_state"], "seeds": args.seeds,
           "macro_f1_note": "sklearn macro average over the labels present in y_true or y_pred of that day "
                            "(same convention as the weekly test macro-F1)", "days": {}}
    preds = {}
    for day in days:
        t0 = time.time()
        ds = make_dataset(test_period_name=day, test_known_size=d["per_day_test_size"], need_val_set=False)
        K = int(ds.class_info.num_classes)
        assert list(ds.class_info.target_names[:K]) == meta["class_names"], "class list differs from the main build"
        df = ds.get_test_df()
        y = df["APP"].to_numpy().astype(np.int64)
        X = build_cnn_tensor(list(df["PPI"]))
        row = {"weekday": dt.datetime.strptime(day, "%Y%m%d").strftime("%a"), "flows": int(len(y)),
               "classes_present": int(len(np.unique(y))), "per_seed": {}}
        preds[f"y_true_{day}"] = y
        for s, net in nets.items():
            p = predict(net, X, device)
            preds[f"y_pred_{day}_seed{s}"] = p
            row["per_seed"][str(s)] = {"macro_f1": float(f1_score(y, p, average="macro")),
                                       "accuracy": float(accuracy_score(y, p)),
                                       "weighted_f1": float(f1_score(y, p, average="weighted"))}
        for k in ("macro_f1", "accuracy", "weighted_f1"):
            v = np.array([row["per_seed"][str(s)][k] for s in nets])
            row[k] = {"mean": float(v.mean()), "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                      "n_seeds": len(v)}
        row["time_s"] = round(time.time() - t0, 1)
        res["days"][day] = row
        print(f"{day} ({row['weekday']}): {row['flows']:,} flows, {row['classes_present']} classes, "
              f"CNN macro-F1 {row['macro_f1']['mean']:.4f} (n={len(nets)}), {row['time_s']} s", flush=True)
    os.makedirs("results/predictions", exist_ok=True)
    np.savez_compressed("results/predictions/cnn_per_day_preds.npz", **preds)
    with open("results/cnn_per_day_test.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("-> results/cnn_per_day_test.json, results/predictions/cnn_per_day_preds.npz")


if __name__ == "__main__":
    main()
