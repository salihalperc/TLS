"""
scripts/verify_report_numbers.py
Recomputes every number used in docs/project_report.md from files in results/ (and the saved
MLP checkpoints), and writes:
  results/verified_numbers.json
  results/per_class_cnn.csv              (regenerated with real service names)
  results/tables/table3_per_class_f1.csv (Service_Name column re-labelled)
  results/tables/top5_confused_cnn.csv
Nothing is hardcoded: if a value cannot be derived it is stored as null with a reason.
Run:  venv/bin/python scripts/verify_report_numbers.py [--with-datazoo]
"""
import os
import sys
import json
import time
import platform
import subprocess
import importlib.metadata as md

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, "src")
from models import FlowMLP, PacketCNN1D, count_parameters  # noqa: E402

P, PRED, LOGS = "results/processed", "results/predictions", "results/logs"


def ms(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
            "n_seeds": int(len(v)), "per_seed": [float(x) for x in v]}


def main(with_datazoo: bool):
    out = {}
    meta = json.load(open(f"{P}/meta.json"))
    label_map = json.load(open("artifacts/label_map.json"))
    K = meta["num_classes"]
    name = lambda i: label_map[str(int(i))]["service_name"]

    # ---------------- 1. split sizes / ratio / class counts ----------------
    ys = {s: np.load(f"{P}/{s}_data.npz")["y"] for s in ["train", "val", "test"]}
    n_tr, n_va, n_te = (len(ys[s]) for s in ["train", "val", "test"])
    cnt = {s: np.bincount(y, minlength=K) for s, y in ys.items()}
    out["splits"] = {
        "train": n_tr, "val": n_va, "test": n_te, "train_plus_val": n_tr + n_va,
        "train_frac_of_train_val": n_tr / (n_tr + n_va), "val_frac_of_train_val": n_va / (n_tr + n_va),
        "num_classes": K,
        "train_min_class_count": int(cnt["train"].min()),
        "train_classes_below_500": int((cnt["train"] < 500).sum()),
        "test_zero_support_classes": [name(i) for i in np.where(cnt["test"] == 0)[0]],
    }

    # ---------------- 2. class weights actually in meta.json (used by src/train_nn.py) ----------------
    w = np.array(meta["class_weights"])
    inv_sqrt = 1 / np.sqrt(cnt["train"])
    out["class_weights_meta"] = {
        "matches_1_over_sqrt_count_normalised_to_mean_1": bool(np.allclose(w, inv_sqrt / inv_sqrt.mean(), rtol=1e-4)),
        "matches_sklearn_balanced": bool(np.allclose(w, n_tr / (K * cnt["train"]), rtol=1e-4)),
        "min": float(w.min()), "max": float(w.max()), "mean": float(w.mean()),
    }

    # ---------------- 3. per-seed metrics recomputed from prediction files ----------------
    res = {}
    for model, seeds in [("cnn", [1, 2, 3]), ("mlp", [1, 2, 3, 4, 5])]:
        val, test, acc, wf1, ttime = [], [], [], [], []
        for s in seeds:
            p = np.load(f"{PRED}/{model}_seed{s}_preds.npz")
            m = json.load(open(f"{PRED}/{model}_seed{s}_metrics.json"))
            test.append(f1_score(p["y_test_true"], p["y_test_pred"], average="macro"))
            acc.append(accuracy_score(p["y_test_true"], p["y_test_pred"]))
            wf1.append(f1_score(p["y_test_true"], p["y_test_pred"], average="weighted"))
            # MLP preds npz has no val predictions -> val F1 comes from metrics json (best val during training)
            val.append(f1_score(p["y_val_true"], p["y_val_pred"], average="macro") if "y_val_pred" in p.files
                       else m["val_macro_f1"])
            ttime.append(m.get("train_time_sec"))
        res[model] = {"val_macro_f1": ms(val), "test_macro_f1": ms(test), "test_accuracy": ms(acc),
                      "test_weighted_f1": ms(wf1), "train_time_sec_per_seed": ttime}
    p = np.load(f"{PRED}/rf_preds.npz")
    rfm = json.load(open(f"{PRED}/rf_metrics.json"))
    res["rf"] = {"n_runs": 1,
                 "val_macro_f1": float(f1_score(p["y_val_true"], p["y_val_pred"], average="macro")),
                 "test_macro_f1": float(f1_score(p["y_test_true"], p["y_test_pred"], average="macro")),
                 "test_accuracy": float(accuracy_score(p["y_test_true"], p["y_test_pred"])),
                 "test_weighted_f1": float(f1_score(p["y_test_true"], p["y_test_pred"], average="weighted")),
                 "config_from_rf_metrics_json": {k: rfm[k] for k in ["best_params", "n_estimators", "avg_tree_depth", "train_time_sec"]}}
    for k in ["rf", "mlp", "cnn"]:
        v = res[k]["val_macro_f1"] if k == "rf" else res[k]["val_macro_f1"]["mean"]
        t = res[k]["test_macro_f1"] if k == "rf" else res[k]["test_macro_f1"]["mean"]
        res[k]["val_to_test_drop_pp"] = (v - t) * 100
        res[k]["val_to_test_drop_rel_pct"] = (v - t) / v * 100
    res["cnn_minus_rf_test_macro_f1_pp"] = (res["cnn"]["test_macro_f1"]["mean"] - res["rf"]["test_macro_f1"]) * 100
    out["metrics"] = res

    # ---------------- 4. epochs from training logs ----------------
    ep = {}
    for f in sorted(os.listdir(LOGS)):
        d = pd.read_csv(f"{LOGS}/{f}")
        ep[f] = {"epochs_run": int(d.epoch.max()), "best_val_epoch": int(d.loc[d.val_macro_f1.idxmax(), "epoch"]),
                 "sum_epoch_time_s": float(d.epoch_time.sum()), "median_epoch_time_s": float(d.epoch_time.median()),
                 "max_epoch_time_s": float(d.epoch_time.max())}
    out["training_logs"] = ep
    out["training_logs_note"] = ("cnn_seed*_log.csv come from src/train_nn.py (the CNN in the report). "
                                 "mlp_seed*_log.csv come from src/train_nn.py with the dropout FlowMLP, NOT the final "
                                 "no-dropout MLP (src/update_mlp_final.py), which logs no epochs/time.")

    # ---------------- 5. parameter counts ----------------
    spec = __import__("importlib.util").util.spec_from_file_location("umf", "src/update_mlp_final.py")
    umf = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(umf)
    out["params"] = {"cnn_PacketCNN1D": count_parameters(PacketCNN1D(3, K)),
                     "mlp_final_no_dropout_FlowMLPFinal": count_parameters(umf.FlowMLPFinal(11, K)),
                     "mlp_dropout_FlowMLP_src_models": count_parameters(FlowMLP(11, K))}

    # ---------------- 6. MLP train macro-F1 from the saved final checkpoints ----------------
    dev = torch.device("cpu")
    Xtr = torch.tensor(np.load(f"{P}/train_data.npz")["X_flow"], dtype=torch.float32)
    Xte = np.load(f"{P}/test_data.npz")["X_flow"]
    tr_f1, repro = [], []
    for s in range(1, 6):
        net = umf.FlowMLPFinal(11, K).to(dev)
        net.load_state_dict(torch.load(f"models/checkpoints/temp_final_mlp_seed{s}.pt", map_location=dev))
        net.eval()
        with torch.no_grad():
            ptr = torch.cat([net(Xtr[i:i + 65536]).argmax(1) for i in range(0, len(Xtr), 65536)]).numpy()
            pte = net(torch.tensor(Xte)).argmax(1).numpy()
        tr_f1.append(f1_score(ys["train"], ptr, average="macro"))
        repro.append(float((pte == np.load(f"{PRED}/mlp_seed{s}_preds.npz")["y_test_pred"]).mean()))
    out["mlp_train_macro_f1"] = ms(tr_f1)
    out["mlp_checkpoint_reproduces_saved_test_preds_fraction"] = repro
    rt_path = f"{PRED}/cnn_seed1_retrain_metrics.json"
    if os.path.exists(rt_path):
        rt = json.load(open(rt_path))
        orig = json.load(open(f"{PRED}/cnn_seed1_metrics.json"))
        rt_preds = np.load(f"{PRED}/cnn_seed1_retrain_preds.npz")["y_test_pred"]
        out["cnn_train_macro_f1"] = {"value": rt["train_macro_f1"], "n_seeds": 1, "source": rt_path}
        out["cnn_seed1_retrain_vs_logged"] = {
            k: {"retrain": rt[k], "logged": orig[k], "diff": rt[k] - orig[k]}
            for k in ["val_macro_f1", "test_macro_f1", "test_accuracy"]}
        out["cnn_seed1_retrain_vs_logged"]["test_pred_agreement"] = float(
            (rt_preds == np.load(f"{PRED}/cnn_seed1_preds.npz")["y_test_pred"]).mean())
        out["cnn_seed1_retrain_vs_logged"]["train_time_sec"] = rt["train_time_sec"]
        out["cnn_seed1_retrain_vs_logged"]["epochs_run"] = rt["epochs_run"]
    else:
        out["cnn_train_macro_f1"] = {"value": None, "reason": "no saved CNN weights / retrain metrics"}

    # ---------------- 7. CPU inference latency, 1,000 test flows ----------------
    def bench(fn, runs=3):
        fn()  # warm-up
        t = []
        for _ in range(runs):
            t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
        return {"mean_ms": float(np.mean(t)), "runs_ms": t}
    x_flow = torch.tensor(Xte[:1000], dtype=torch.float32)
    x_ppi = torch.tensor(np.load(f"{P}/test_data.npz")["X_ppi"][:1000], dtype=torch.float32)
    cnn = PacketCNN1D(3, K)
    ck = torch.load("models/cnn.pt", map_location="cpu") if os.path.exists("models/cnn.pt") else {}
    cnn_weights = "models/cnn.pt (trained, seed 1)" if "state_dict" in ck else "random init"
    if "state_dict" in ck:
        cnn.load_state_dict(ck["state_dict"])
    cnn.eval()
    with torch.no_grad():
        out["inference_cpu_1k"] = {
            "mlp_final_seed1": bench(lambda: net.eval()(x_flow)),
            "cnn_PacketCNN1D": bench(lambda: cnn(x_ppi)),
            "cnn_weights": cnn_weights,
            "torch_threads": torch.get_num_threads(),
            "note": "RF latency is measured in scripts/rf_train_eval.py on the re-fitted RF.",
        }

    # ---------------- 8. per-class CNN table + confused pairs (seed 1) with names ----------------
    c1 = np.load(f"{PRED}/cnn_seed1_preds.npz")
    yt, yp = c1["y_test_true"], c1["y_test_pred"]
    pr, rc, f1c, sup = precision_recall_fscore_support(yt, yp, labels=range(K), zero_division=0)
    rows = [{"class_index": i, "app_code": label_map[str(i)]["app_code"], "service_name": name(i),
             "category_name": label_map[str(i)]["category_name"], "train_support": int(cnt["train"][i]),
             "test_support": int(sup[i]), "precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4),
             "f1_score": round(float(f1c[i]), 4)} for i in range(K)]
    pd.DataFrame(rows).to_csv("results/per_class_cnn.csv", index=False)

    t3 = pd.read_csv("results/tables/table3_per_class_f1.csv")
    t3["Service_Name"] = [name(i) for i in t3["Class_Index"]]
    t3.to_csv("results/tables/table3_per_class_f1.csv", index=False)

    cm = np.zeros((K, K), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    np.fill_diagonal(cm, 0)
    top = np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1][:5], cm.shape))[0]
    other = {s: np.load(f"{PRED}/cnn_seed{s}_preds.npz") for s in [2, 3]}
    pairs = []
    for t, q in top:
        pairs.append({"true_service": name(t), "pred_service": name(q), "count_seed1": int(cm[t, q]),
                      "true_test_support": int(sup[t]), "share_of_true_class_pct": round(100 * cm[t, q] / sup[t], 1),
                      "count_seed2": int(((other[2]["y_test_true"] == t) & (other[2]["y_test_pred"] == q)).sum()),
                      "count_seed3": int(((other[3]["y_test_true"] == t) & (other[3]["y_test_pred"] == q)).sum()),
                      "true_provider": label_map[str(t)]["provider"], "pred_provider": label_map[str(q)]["provider"],
                      "true_category": label_map[str(t)]["category_name"], "pred_category": label_map[str(q)]["category_name"]})
    pd.DataFrame(pairs).to_csv("results/tables/top5_confused_cnn.csv", index=False)
    out["top5_confused_cnn_seed1"] = pairs

    # ---------------- 9. MLP sanity table ----------------
    out["mlp_sanity_csv"] = pd.read_csv("results/mlp_sanity.csv").to_dict(orient="records")

    # ---------------- 10. environment ----------------
    def sysctl(k):
        try:
            return subprocess.check_output(["sysctl", "-n", k]).decode().strip()
        except Exception:
            return None
    out["environment"] = {"cpu": sysctl("machdep.cpu.brand_string"),
                          "ram_gb": (int(sysctl("hw.memsize")) / 2**30) if sysctl("hw.memsize") else None,
                          "platform": platform.platform(),
                          "versions": {p: md.version(p) for p in ["cesnet-datazoo", "scikit-learn", "torch", "numpy"]}}

    # ---------------- 11. datazoo-side facts (full split sizes, filtered classes) ----------------
    if with_datazoo:
        from build_label_map import get_datazoo_known_apps
        apps, _, kac = get_datazoo_known_apps()
        kept = {int(float(c)) for c in meta["categories"]}
        removed = [i for i in range(len(apps)) if i not in kept]
        tr_counts_by_class = np.array([kac["Train"].iloc[int(float(c))] for c in meta["categories"]])
        out["datazoo"] = {
            "known_apps": len(apps),
            "full_split_sizes": {k: int(v) for k, v in kac.sum().items()},
            "full_train_frac_of_train_val": float(kac["Train"].sum() / (kac["Train"].sum() + kac["Validation"].sum())),
            "removed_classes": [{"app_code": i, "service": apps[i], **{k: int(v) for k, v in kac.iloc[i].items()}}
                                for i in removed],
            "apps_with_full_train_count_below_500": [apps[i] for i in np.where(kac["Train"].values < 500)[0]],
            "min_full_train_count_of_kept_classes": int(tr_counts_by_class.min()),
            "subsample_ratio_train_by_class_min_median_max": [float(x) for x in np.percentile(
                cnt["train"] / tr_counts_by_class, [0, 50, 100])],
            "zotero_counts_full_vs_ours": {"full": {k: int(v) for k, v in kac.loc["zotero"].items()},
                                            "ours": {s: int(cnt[s][[i for i in range(K) if name(i) == "zotero"][0]])
                                                     for s in cnt}},
        }

    with open("results/verified_numbers.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False)[:20000])


if __name__ == "__main__":
    main(with_datazoo="--with-datazoo" in sys.argv)
