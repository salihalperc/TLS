"""
scripts/verify_report_numbers.py
Recomputes every number used in docs/project_report.md from files in results/ (and the saved
MLP checkpoints), and writes:
  results/verified_numbers.json
  results/per_class_cnn.csv              (regenerated with real service names)
  results/tables/table3_per_class_f1.csv (Service_Name column re-labelled)
  results/tables/top5_confused_cnn.csv
Nothing is hardcoded: if a value cannot be derived it is stored as null with a reason.
Run:  venv/bin/python scripts/verify_report_numbers.py [--with-datazoo] [--reuse-latency]
  --with-datazoo   recompute the `datazoo` block (loads cesnet-datazoo); without it the block of the existing
                   results/verified_numbers.json is kept unchanged (listed in `reused_from_previous_run`)
  --reuse-latency  keep `inference_cpu_1k` from the existing file instead of re-timing (timings vary run to run
                   and the report cites the stored values; listed in `reused_from_previous_run`)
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


def main(with_datazoo: bool, reuse_latency: bool = False):
    out = {}
    prev = json.load(open("results/verified_numbers.json")) if os.path.exists("results/verified_numbers.json") else {}
    reused = []
    meta = json.load(open(f"{P}/meta.json"))
    # class names of THIS build (results/processed is written by src/preprocess.py together with the
    # predictions' label order); artifacts/label_map.json is only refreshed when the models are published
    label_map = json.load(open(f"{P}/label_map.json"))
    assert [label_map[str(i)]["service_name"] for i in range(meta["num_classes"])] == meta["class_names"]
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
    # mlp_cnnsettings = MLP ablation: final MLP (FlowMLPFinal) trained by src/train_nn.py --model mlp_final with the
    # CNN training settings (pre-registered in docs/status.md: seeds 1-5, separate table, no tuning)
    for model, seeds in [("cnn", [1, 2, 3]), ("mlp", [1, 2, 3, 4, 5]), ("mlp_cnnsettings", [1, 2, 3, 4, 5])]:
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
                      "test_weighted_f1": ms(wf1), "train_time_sec_per_seed": ttime,
                      "train_time_sec": ms(ttime) if None not in ttime else None}
    p = np.load(f"{PRED}/rf_preds.npz")
    rfm = json.load(open(f"{PRED}/rf_metrics.json"))
    res["rf"] = {"n_runs": 1,
                 "val_macro_f1": float(f1_score(p["y_val_true"], p["y_val_pred"], average="macro")),
                 "test_macro_f1": float(f1_score(p["y_test_true"], p["y_test_pred"], average="macro")),
                 "test_accuracy": float(accuracy_score(p["y_test_true"], p["y_test_pred"])),
                 "test_weighted_f1": float(f1_score(p["y_test_true"], p["y_test_pred"], average="weighted")),
                 "config_from_rf_metrics_json": {k: rfm[k] for k in ["best_params", "n_estimators", "avg_tree_depth", "train_time_sec"]}}
    for k in ["rf", "mlp", "cnn", "mlp_cnnsettings"]:
        v = res[k]["val_macro_f1"] if k == "rf" else res[k]["val_macro_f1"]["mean"]
        t = res[k]["test_macro_f1"] if k == "rf" else res[k]["test_macro_f1"]["mean"]
        res[k]["val_to_test_drop_pp"] = (v - t) * 100
        res[k]["val_to_test_drop_rel_pct"] = (v - t) / v * 100
    res["cnn_minus_rf_test_macro_f1_pp"] = (res["cnn"]["test_macro_f1"]["mean"] - res["rf"]["test_macro_f1"]) * 100

    # MLP ablation: per-seed training details from its metrics json and epoch logs. Wall-clock stalls: epochs the
    # user flagged from the logs (likely sleep / App Nap, cause unverified) and, by rule, epochs > 2x the seed median.
    abl = res["mlp_cnnsettings"]
    abl_m = {s: json.load(open(f"{PRED}/mlp_cnnsettings_seed{s}_metrics.json")) for s in range(1, 6)}
    abl_l = {s: pd.read_csv(f"{LOGS}/mlp_cnnsettings_seed{s}_log.csv") for s in range(1, 6)}
    flagged = {2: [44, 45, 46], 3: [4]}
    med = {s: float(d.epoch_time.median()) for s, d in abl_l.items()}
    abl.update({
        "source": "results/predictions/mlp_cnnsettings_seed{1..5}_{preds.npz,metrics.json}, "
                  "results/logs/mlp_cnnsettings_seed{1..5}_log.csv (src/train_nn.py --model mlp_final)",
        "train_macro_f1": ms([abl_m[s]["train_macro_f1"] for s in range(1, 6)]),
        "epochs_run_per_seed": [abl_m[s]["epochs_run"] for s in range(1, 6)],
        "best_val_epoch_per_seed": [abl_m[s]["best_val_epoch"] for s in range(1, 6)],
        "max_epochs": None,  # filled below from config.yaml
        "device_per_seed": [abl_m[s]["device"] for s in range(1, 6)],
        "median_epoch_time_s_per_seed": [med[s] for s in range(1, 6)],
        "train_time_median_epoch_x_epochs_s": ms([med[s] * len(abl_l[s]) for s in range(1, 6)]),
        "stalls_flagged": {f"seed{s}": [{"epoch": e, "epoch_time_s": float(abl_l[s].set_index("epoch").epoch_time[e]),
                                         "seed_median_s": med[s]} for e in eps] for s, eps in flagged.items()},
        "epochs_over_2x_seed_median": {f"seed{s}": [{"epoch": int(r.epoch), "epoch_time_s": float(r.epoch_time)}
                                                    for r in d[d.epoch_time > 2 * med[s]].itertuples()]
                                       for s, d in abl_l.items()},
        "stalls_note": "stalls change wall-clock train_time_sec only; train_time_median_epoch_x_epochs_s is robust to them",
    })
    import yaml
    abl["max_epochs"] = int(yaml.safe_load(open("config.yaml"))["nn"]["epochs"])
    abl["seeds_stopped_at_max_epochs"] = [s for s in range(1, 6) if abl_m[s]["epochs_run"] == abl["max_epochs"]]
    tm = lambda k: res[k]["test_macro_f1"] if k == "rf" else res[k]["test_macro_f1"]["mean"]
    res["decomposition_test_macro_f1"] = {
        "cnn_minus_mlp_final_pp": (tm("cnn") - tm("mlp")) * 100,
        "mlp_cnnsettings_minus_mlp_final_pp": (tm("mlp_cnnsettings") - tm("mlp")) * 100,
        "cnn_minus_mlp_cnnsettings_pp": (tm("cnn") - tm("mlp_cnnsettings")) * 100,
        "rf_minus_mlp_cnnsettings_pp": (tm("rf") - tm("mlp_cnnsettings")) * 100,
        "share_of_cnn_mlp_final_gap_from_training_settings_pct": (tm("mlp_cnnsettings") - tm("mlp")) / (tm("cnn") - tm("mlp")) * 100,
        "share_of_cnn_mlp_final_gap_from_input_and_architecture_pct": (tm("cnn") - tm("mlp_cnnsettings")) / (tm("cnn") - tm("mlp")) * 100,
        "note": "differences of mean test macro-F1 (CNN n=3, MLP final n=5, MLP ablation n=5, RF n=1); "
                "training settings were changed together, so no single setting's share is known",
    }
    out["metrics"] = res

    # ---------------- 3b. category-level view of the same test predictions ----------------
    # Service-trained models evaluated at category level: y_true / y_pred (service ids) are mapped to
    # category_name of results/processed/label_map.json. No model was trained on categories.
    cats = sorted({label_map[str(i)]["category_name"] for i in range(K)})
    to_cat = np.array([cats.index(label_map[str(i)]["category_name"]) for i in range(K)])

    def cat_scores(f):
        p = np.load(f)
        t, q = to_cat[p["y_test_true"]], to_cat[p["y_test_pred"]]
        return accuracy_score(t, q), f1_score(t, q, average="macro")

    cl = {}
    for model, files in [("rf", [f"{PRED}/rf_preds.npz"]),
                         ("mlp", [f"{PRED}/mlp_seed{s}_preds.npz" for s in range(1, 6)]),
                         ("mlp_cnnsettings", [f"{PRED}/mlp_cnnsettings_seed{s}_preds.npz" for s in range(1, 6)]),
                         ("cnn", [f"{PRED}/cnn_seed{s}_preds.npz" for s in range(1, 4)])]:
        sc = [cat_scores(f) for f in files]
        if model == "rf":
            cl[model] = {"category_test_accuracy": float(sc[0][0]), "category_test_macro_f1": float(sc[0][1]),
                         "service_test_accuracy": res["rf"]["test_accuracy"],
                         "service_test_macro_f1": res["rf"]["test_macro_f1"], "n_runs": 1}
        else:
            cl[model] = {"category_test_accuracy": ms([a for a, _ in sc]),
                         "category_test_macro_f1": ms([b for _, b in sc]),
                         "service_test_accuracy": res[model]["test_accuracy"],
                         "service_test_macro_f1": res[model]["test_macro_f1"]}
    p1 = np.load(f"{PRED}/cnn_seed1_preds.npz")
    err = p1["y_test_true"] != p1["y_test_pred"]
    same = to_cat[p1["y_test_true"][err]] == to_cat[p1["y_test_pred"][err]]
    yt_cat = to_cat[ys["test"]]
    out["metrics_category_level"] = {
        "source": "results/predictions/{rf,mlp_seed1-5,mlp_cnnsettings_seed1-5,cnn_seed1-3}_preds.npz "
                  "(y_test_true, y_test_pred) mapped service -> category_name via results/processed/label_map.json",
        "note": "service-trained models evaluated at category level (a service prediction counts as correct if its "
                "category equals the true service's category); these are NOT models trained on categories. "
                "Macro-F1 over the categories present in y_true or y_pred; mean +- sample std (ddof=1) over seeds.",
        "n_categories_in_label_map": len(cats),
        "n_categories_in_test": int(len(np.unique(yt_cat))),
        "categories_without_test_support": [c for i, c in enumerate(cats) if i not in set(yt_cat.tolist())],
        "models": cl,
        "cnn_seed1_service_errors": int(err.sum()),
        "cnn_seed1_service_errors_within_true_category": int(same.sum()),
        "cnn_seed1_share_of_service_errors_within_true_category": float(same.mean()),
    }

    # ---------------- 4. epochs from training logs ----------------
    ep = {}
    for f in sorted(f for f in os.listdir(LOGS) if f.endswith(".csv")):
        d = pd.read_csv(f"{LOGS}/{f}")
        ep[f] = {"epochs_run": int(d.epoch.max()), "best_val_epoch": int(d.loc[d.val_macro_f1.idxmax(), "epoch"]),
                 "sum_epoch_time_s": float(d.epoch_time.sum()), "median_epoch_time_s": float(d.epoch_time.median()),
                 "max_epoch_time_s": float(d.epoch_time.max())}
    out["training_logs"] = ep
    out["training_logs_note"] = ("cnn_seed*_log.csv come from src/train_nn.py (the CNN in the report); "
                                 "mlp_final_seed*_log.csv come from src/update_mlp_final.py (final no-dropout MLP); "
                                 "mlp_cnnsettings_seed*_log.csv come from src/train_nn.py --model mlp_final (MLP ablation). "
                                 "best_val_epoch = first epoch with the maximum val_macro_f1 in the log.")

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
    cnn_m = {s: json.load(open(f"{PRED}/cnn_seed{s}_metrics.json")) for s in [1, 2, 3]}
    if all("train_macro_f1" in m for m in cnn_m.values()):
        out["cnn_train_macro_f1"] = {**ms([cnn_m[s]["train_macro_f1"] for s in [1, 2, 3]]),
                                     "source": "results/predictions/cnn_seed{1,2,3}_metrics.json train_macro_f1"}
    out["cnn_metrics_json"] = {f"seed{s}": {k: m.get(k) for k in ["epochs_run", "best_val_epoch", "evaluated_weights",
                                                                  "device", "train_time_sec", "num_params"]}
                               for s, m in cnn_m.items()}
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
    elif "cnn_train_macro_f1" not in out:
        out["cnn_train_macro_f1"] = {"value": None, "reason": "no saved CNN weights / retrain metrics"}

    # ---------------- 7. CPU inference latency, 1,000 test flows: one protocol for all three models ----------------
    # same thread count for torch (intra-op) and RF n_jobs, 1 warm-up call, LAT_RUNS timed calls on the same
    # 1,000 test flows, CPU only; median and IQR (25th-75th percentile) reported
    import hashlib
    import platform as _pf
    import joblib
    import sklearn
    LAT_THREADS, LAT_RUNS, LAT_N = 4, 20, 1000
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest() if os.path.exists(f) else None

    def bench(fn):
        fn()  # warm-up
        t = []
        for _ in range(LAT_RUNS):
            t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
        q1, med, q3 = np.percentile(t, [25, 50, 75])
        return {"median_ms": float(med), "iqr_ms": [float(q1), float(q3)], "iqr_width_ms": float(q3 - q1),
                "min_ms": float(min(t)), "max_ms": float(max(t)), "runs_ms": t}

    if reuse_latency:
        assert "inference_cpu_1k" in prev, "--reuse-latency: results/verified_numbers.json has no inference_cpu_1k"
        out["inference_cpu_1k"] = prev["inference_cpu_1k"]
        reused.append("inference_cpu_1k")
    else:
        te_all = np.load(f"{P}/test_data.npz")
        x_flow = torch.tensor(te_all["X_flow"][:LAT_N], dtype=torch.float32)
        x_ppi = torch.tensor(te_all["X_ppi"][:LAT_N], dtype=torch.float32)
        x_rf = te_all["X_flow"][:LAT_N].astype(np.float32)          # same dtype as src/train_rf.py
        manifest_sha = json.load(open("models/manifest.json"))["artifact_sha256_hashes"]
        torch.set_num_threads(LAT_THREADS)
        lat = {}
        with torch.no_grad():
            ck = torch.load("models/mlp.pt", map_location="cpu")
            mlp1 = umf.FlowMLPFinal(ck["config"]["in_features"], ck["config"]["num_classes"], ck["config"]["hidden_dims"])
            mlp1.load_state_dict(ck["state_dict"]); mlp1.eval()
            lat["mlp"] = {"model": "models/mlp.pt (MLP seed 1)", **bench(lambda: mlp1(x_flow))}
            ck = torch.load("models/cnn.pt", map_location="cpu")
            cnn = PacketCNN1D(ck["config"]["in_channels"], ck["config"]["num_classes"])
            cnn.load_state_dict(ck["state_dict"]); cnn.eval()
            lat["cnn"] = {"model": f"models/cnn.pt (tag {ck['config']['tag']})", **bench(lambda: cnn(x_ppi))}
        if os.path.exists("models/rf.joblib"):
            t0 = time.perf_counter()
            rf = joblib.load("models/rf.joblib")
            rf_load_s = time.perf_counter() - t0
            rf.set_params(n_jobs=LAT_THREADS)
            lat["rf"] = {"model": "models/rf.joblib", "load_time_s": rf_load_s,
                         "sha256_matches_manifest": sha("models/rf.joblib") == manifest_sha.get("models/rf.joblib"),
                         **bench(lambda: rf.predict(x_rf))}
            del rf
        else:
            lat["rf"] = {"value": None, "reason": "models/rf.joblib missing (git-ignored; scripts/rf_train_eval.py writes it)"}
        out["inference_cpu_1k"] = {
            "protocol": {"device": "cpu", "flows_per_call": LAT_N, "first_test_flows": True, "warm_up_calls": 1,
                         "timed_calls": LAT_RUNS, "threads": LAT_THREADS,
                         "torch_num_threads": torch.get_num_threads(), "rf_n_jobs": LAT_THREADS,
                         "timer": "time.perf_counter", "statistic": "median, IQR = 25th-75th percentile",
                         "batch": "one call on all 1,000 flows (models in eval mode / torch.no_grad)"},
            "hardware": {"cpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
                         if _pf.system() == "Darwin" else _pf.processor(),
                         "platform": _pf.platform()},
            "versions": {"torch": torch.__version__, "scikit-learn": sklearn.__version__, "numpy": np.__version__},
            **lat,
        }

    # ---------------- 8. per-class CNN table + confused pairs (seed 1) with names ----------------
    c1 = np.load(f"{PRED}/cnn_seed1_preds.npz")
    yt, yp = c1["y_test_true"], c1["y_test_pred"]
    pr, rc, f1c, sup = precision_recall_fscore_support(yt, yp, labels=range(K), zero_division=0)
    rows = [{"class_index": i, "service_name": name(i),
             "category_name": label_map[str(i)]["category_name"], "train_support": int(cnt["train"][i]),
             "test_support": int(sup[i]), "precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4),
             "f1_score": round(float(f1c[i]), 4)} for i in range(K)]
    pd.DataFrame(rows).to_csv("results/per_class_cnn.csv", index=False)

    # per-class summary, read back from the CSV just written (the file the report's table cites)
    from scipy.stats import spearmanr
    pc = pd.read_csv("results/per_class_cnn.csv")
    rho, pval = spearmanr(pc["recall"], pc["train_support"])
    low = pc[pc["recall"] < 0.70]
    out["per_class_cnn_seed1"] = {
        "source": "results/per_class_cnn.csv (CNN seed 1 = models/cnn.pt, test week)",
        "n_classes": int(len(pc)),
        "median_recall": float(pc["recall"].median()),
        "n_recall_below_0.70": int(len(low)),
        "n_recall_below_0.50": int((pc["recall"] < 0.50).sum()),
        "spearman_recall_vs_train_support": {"rho": float(rho), "p_value": float(pval), "n": int(len(pc)),
                                             "method": "scipy.stats.spearmanr (average ranks for ties)"},
        "median_train_support_all": float(pc["train_support"].median()),
        "median_train_support_recall_below_0.70": float(low["train_support"].median()),
        "n_recall_below_0.70_with_train_support_below_500": int((low["train_support"] < 500).sum()),
        "n_train_support_below_500": int((pc["train_support"] < 500).sum()),
    }

    # ---------------- 8b. offline top-1 / top-3 accuracy of the demo model (CPU inference on the stored test tensors) ----
    ck = torch.load("models/cnn.pt", map_location="cpu")
    net = PacketCNN1D(ck["config"]["in_channels"], ck["config"]["num_classes"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    with np.load(f"{P}/test_data.npz") as z:
        Xp = torch.tensor(z["X_ppi"], dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        top3 = torch.cat([net(Xp[i:i + 8192]).topk(3, dim=1).indices for i in range(0, len(Xp), 8192)]).numpy()
    hit = top3 == ys["test"][:, None]
    out["cnn_demo_model_test_topk"] = {
        "source": f"models/cnn.pt (tag {ck['config']['tag']}) on {P}/test_data.npz X_ppi, CPU inference",
        "n": int(len(top3)), "top1_correct": int(hit[:, 0].sum()), "top3_correct": int(hit.any(axis=1).sum()),
        "top1_accuracy": float(hit[:, 0].mean()), "top3_accuracy": float(hit.any(axis=1).mean()),
        "top1_agreement_with_saved_seed1_preds": float((top3[:, 0] == yp).mean()),
        "inference_time_s": time.perf_counter() - t0,
    }
    del Xp

    os.makedirs("results/tables", exist_ok=True)
    if os.path.exists("results/tables/table3_per_class_f1.csv"):   # written by scripts/regenerate_outputs.py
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
    out["mlp_sanity_csv"] = (pd.read_csv("results/mlp_sanity.csv").to_dict(orient="records")
                             if os.path.exists("results/mlp_sanity.csv") else
                             {"value": None, "reason": "results/mlp_sanity.csv not produced for this run "
                                                       "(scripts/mlp_sanity_check.py not re-run)"})

    # ---------------- 9b. per-day CNN evaluation (scripts/eval_cnn_per_day.py outputs) ----------------
    pd_path, pdz_path = "results/cnn_per_day_test.json", f"{PRED}/cnn_per_day_preds.npz"
    if os.path.exists(pd_path) and os.path.exists(pdz_path):
        pj, pz = json.load(open(pd_path)), np.load(pdz_path)
        days = sorted(pj["days"])
        seeds = [int(s) for s in pj["seeds"]]
        present = {dd: set(np.unique(pz[f"y_true_{dd}"]).tolist()) for dd in days}
        common = sorted(set.intersection(*present.values()))
        per_day = {}
        for dd in days:
            yt = pz[f"y_true_{dd}"]
            preds = {s: pz[f"y_pred_{dd}_seed{s}"] for s in seeds}
            per_day[dd] = {
                "weekday": pj["days"][dd]["weekday"], "flows": int(len(yt)), "classes_present": len(present[dd]),
                "macro_f1": ms([f1_score(yt, preds[s], average="macro") for s in seeds]),
                "accuracy": ms([accuracy_score(yt, preds[s]) for s in seeds]),
                "weighted_f1": ms([f1_score(yt, preds[s], average="weighted") for s in seeds]),
                "macro_f1_common_classes": ms([f1_score(yt, preds[s], labels=common, average="macro") for s in seeds]),
                "absent_classes_predicted_per_seed": [len(set(np.unique(preds[s]).tolist()) - present[dd]) for s in seeds],
            }
        out["cnn_per_day"] = {
            "source": f"{pd_path}, {pdz_path} (recomputed from the label-only predictions)",
            "n_classes_present_all_days": len(common),
            "macro_f1_note": "macro_f1 = sklearn macro over labels in y_true or y_pred of that day (absent classes that "
                             "are predicted count as F1 0); macro_f1_common_classes = macro over the classes present "
                             "in y_true on all days. Per-day subsets are independent of the weekly 200k test subset; "
                             "do not average them into a test number.",
            "days": per_day,
        }

    # ---------------- 9c. label index order: this build vs artifacts/label_map.json ----------------
    if os.path.exists("artifacts/label_map.json"):
        art = json.load(open("artifacts/label_map.json"))
        an = [art[str(i)]["service_name"] for i in range(len(art))]
        bn = meta["class_names"]
        out["label_order_vs_artifacts"] = {
            "artifacts_label_map_classes": len(an), "same_class_set": set(an) == set(bn), "same_order": an == bn,
            "indices_with_different_class": int(sum(a != b for a, b in zip(an, bn))),
            "note": "artifacts/label_map.json must equal results/processed/label_map.json (same build)",
        }

    # ---------------- 9d. categories (label_map category_name) and zero-support classes per split ----------------
    cats = pd.Series([label_map[str(i)]["category_name"] for i in range(K)]).fillna("(none)")
    out["categories"] = {"n_categories": int(cats.nunique()),
                         "classes_per_category": {k: int(v) for k, v in cats.value_counts().sort_index().items()},
                         "source": f"{P}/label_map.json category_name (datazoo class_info.categories_mapping)"}
    out["zero_support_classes"] = {s: [name(i) for i in np.where(cnt[s] == 0)[0]] for s in ["train", "val", "test"]}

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
    if not with_datazoo and "datazoo" in prev:
        out["datazoo"] = prev["datazoo"]
        reused.append("datazoo")
    if with_datazoo:
        from data import make_dataset
        from preprocess import _full_train_app_counts     # flows per app on given dates, read from the datazoo DB
        d = meta["data_config"]
        ds = make_dataset()
        assert list(ds.class_info.target_names[:K]) == meta["class_names"]
        full = {"train": _full_train_app_counts(ds, d["train_dates"]),
                "val": _full_train_app_counts(ds, d["val_dates"]),
                "test": _full_train_app_counts(ds, meta["test_dates"])}
        names = meta["class_names"]
        thr = d["min_train_samples_per_app"]
        with_val = {a: full["train"].get(a, 0) + full["val"].get(a, 0) for a in set(full["train"]) | set(full["val"])}
        kept_if_val_counted = {a for a, c in with_val.items() if c >= thr}
        ftr = np.array([full["train"].get(n, 0) for n in names])
        zi = names.index("zotero")
        out["datazoo"] = {
            "apps_on_train_dates": len(full["train"]),
            "known_classes_after_filter": K,
            "filter_counted_on_dates": d["train_dates"],
            "filter_counts_include_val_date": bool(set(d["val_dates"]) & set(d["train_dates"])),
            "classes_changed_if_val_date_were_counted": sorted(kept_if_val_counted ^ set(names)),
            "full_split_sizes_kept_classes": {s: int(sum(full[s].get(n, 0) for n in names)) for s in full},
            "full_split_sizes_all_apps": {s: int(sum(full[s].values())) for s in full},
            "full_train_frac_of_train_val": float(ftr.sum() / (ftr.sum() + sum(full["val"].get(n, 0) for n in names))),
            "removed_classes": [{"service": a, **{s: int(full[s].get(a, 0)) for s in full}}
                                for a in sorted(set(full["train"]) - set(names))],
            "apps_with_full_train_count_below_500": sorted(a for a, c in full["train"].items() if c < thr),
            "min_full_train_count_of_kept_classes": int(ftr.min()),
            "min_full_train_count_class": names[int(ftr.argmin())],
            "subsample_ratio_train_by_class_min_median_max": [float(x) for x in np.percentile(
                cnt["train"] / ftr, [0, 50, 100])],
            "zotero_counts_full_vs_ours": {"full": {s: int(full[s].get("zotero", 0)) for s in full},
                                            "ours": {s: int(cnt[s][zi]) for s in cnt}},
        }

    out["reused_from_previous_run"] = reused
    with open("results/verified_numbers.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False)[:20000])


if __name__ == "__main__":
    main(with_datazoo="--with-datazoo" in sys.argv, reuse_latency="--reuse-latency" in sys.argv)
