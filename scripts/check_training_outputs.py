"""
scripts/check_training_outputs.py
Checks that a training step of docs/training_commands.md finished correctly. Prints OK / FAIL per check and exits 1
on any failure. It only reads files; nothing is written.

  venv/bin/python scripts/check_training_outputs.py rf       # src/train_rf.py + scripts/rf_train_eval.py
  venv/bin/python scripts/check_training_outputs.py mlp      # src/update_mlp_final.py (5 seeds)
  venv/bin/python scripts/check_training_outputs.py cnn      # src/train_nn.py --model cnn, seeds 1-3
  venv/bin/python scripts/check_training_outputs.py perday   # scripts/eval_cnn_per_day.py
  venv/bin/python scripts/check_training_outputs.py mlp_ablation  # src/train_nn.py --model mlp_final, seeds 1-5
  venv/bin/python scripts/check_training_outputs.py all
"""
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
CFG = yaml.safe_load(open("config.yaml"))
P, PRED = CFG["preprocessing"]["processed_dir"], "results/predictions"
META = json.load(open(f"{P}/meta.json"))
Y = {s: np.load(f"{P}/{s}_data.npz")["y"] for s in ("val", "test")}
fails = []


def check(cond, msg):
    print(("OK    " if cond else "FAIL  ") + msg)
    if not cond:
        fails.append(msg)
    return cond


def newer_than_data(path):
    return os.path.getmtime(path) > os.path.getmtime(f"{P}/meta.json")


def preds(path, splits=("val", "test")):
    if not check(os.path.exists(path), f"{path} exists"):
        return
    d = np.load(path)
    check(not any(k.endswith("_proba") for k in d.files), f"{path}: labels only ({sorted(d.files)})")
    for s in splits:
        check(np.array_equal(d[f"y_{s}_true"], Y[s]), f"{path}: y_{s}_true == {P}/{s}_data.npz y")
        p = d[f"y_{s}_pred"]
        check(len(p) == len(Y[s]) and p.min() >= 0 and p.max() < META["num_classes"],
              f"{path}: y_{s}_pred has {len(p):,} labels in [0, {META['num_classes']})")
    check(newer_than_data(path), f"{path} was written after the current data build")


def metrics(path, keys):
    if not check(os.path.exists(path), f"{path} exists"):
        return {}
    m = json.load(open(path))
    for k in keys:
        check(m.get(k) is not None, f"{path}: {k} = {m.get(k)}")
    return m


def rf():
    m = metrics(f"{PRED}/rf_metrics.json", ["best_params", "train_time_sec", "val_macro_f1", "test_macro_f1"])
    preds(f"{PRED}/rf_preds.npz")
    e = metrics("results/rf_train_eval.json", ["fit_time_s", "train_macro_f1", "inference_cpu_1k_ms"])
    if e:
        check(e["reproduces_saved_test_preds_fraction"] == 1.0 and e["reproduces_saved_val_preds_fraction"] == 1.0,
              f"rf_train_eval re-fit reproduces train_rf predictions exactly (val {e['reproduces_saved_val_preds_fraction']}, "
              f"test {e['reproduces_saved_test_preds_fraction']})")
        check(e["params"]["max_depth"] == m.get("best_params", {}).get("max_depth"), "re-fit uses the grid's best params")
    check(os.path.exists("models/rf.joblib") and newer_than_data("models/rf.joblib"), "models/rf.joblib written after the data build")


def mlp():
    for s in range(1, 6):
        m = metrics(f"{PRED}/mlp_seed{s}_metrics.json", ["train_time_sec", "epochs_run", "best_val_epoch", "test_macro_f1"])
        if m:
            check(m["train_time_sec"] != 12.5 and m["train_time_sec"] > 0, f"mlp seed {s}: measured train time {m['train_time_sec']:.1f} s")
        preds(f"{PRED}/mlp_seed{s}_preds.npz")
        check(os.path.exists(f"models/checkpoints/temp_final_mlp_seed{s}.pt"), f"checkpoint seed {s} exists")
        check(os.path.exists(f"results/logs/mlp_final_seed{s}_log.csv"), f"epoch log seed {s} exists")


def cnn():
    import torch
    for s in CFG["seeds"]:
        m = metrics(f"{PRED}/cnn_seed{s}_metrics.json", ["train_time_sec", "epochs_run", "best_val_epoch", "train_macro_f1",
                                                         "test_macro_f1", "evaluated_weights"])
        preds(f"{PRED}/cnn_seed{s}_preds.npz")
        check(os.path.exists(f"results/logs/cnn_seed{s}_log.csv"), f"epoch log seed {s} exists")
        path = f"models/cnn_seed{s}.pt"
        if check(os.path.exists(path), f"{path} exists"):
            ck = torch.load(path, map_location="cpu")
            check("state_dict" in ck and ck["config"]["num_classes"] == META["num_classes"] and ck["config"]["seed"] == s,
                  f"{path}: weights, {ck['config'].get('num_classes')} classes, seed {ck['config'].get('seed')}")
            check(newer_than_data(path), f"{path} written after the data build")
        if m:
            check(m["best_val_epoch"] <= m["epochs_run"], f"cnn seed {s}: best epoch {m['best_val_epoch']} of {m['epochs_run']}")


def mlp_ablation():
    """Final MLP (FlowMLPFinal) with the CNN training settings of src/train_nn.py; seeds 1-5 (pre-registered)."""
    import torch
    for s in range(1, 6):
        tag = f"mlp_cnnsettings_seed{s}"
        mpath = f"{PRED}/{tag}_metrics.json"
        m = metrics(mpath, ["train_time_sec", "epochs_run", "best_val_epoch", "train_macro_f1",
                            "test_macro_f1", "evaluated_weights", "device"])
        if m:
            check(m.get("model_name") == "MLP_FINAL" and m.get("seed") == s, f"{mpath}: model {m.get('model_name')}, seed {m.get('seed')}")
            check(newer_than_data(mpath), f"{mpath} written after the data build")
        preds(f"{PRED}/{tag}_preds.npz")
        log = f"results/logs/{tag}_log.csv"
        if check(os.path.exists(log), f"epoch log seed {s} exists"):
            check(newer_than_data(log), f"{log} written after the data build")
        path = f"models/checkpoints/{tag}.pt"
        if check(os.path.exists(path), f"{path} exists"):
            ck = torch.load(path, map_location="cpu")
            check("state_dict" in ck and ck["config"]["model_type"] == "FlowMLPFinal"
                  and ck["config"]["num_classes"] == META["num_classes"] and ck["config"]["seed"] == s,
                  f"{path}: {ck['config'].get('model_type')} weights, {ck['config'].get('num_classes')} classes, seed {ck['config'].get('seed')}")
            check(newer_than_data(path), f"{path} written after the data build")
        if m:
            check(m["best_val_epoch"] <= m["epochs_run"], f"mlp_ablation seed {s}: best epoch {m['best_val_epoch']} of {m['epochs_run']}")


def perday():
    path = "results/cnn_per_day_test.json"
    if not check(os.path.exists(path), f"{path} exists"):
        return
    r = json.load(open(path))
    check(sorted(r["days"]) == META["test_dates"], f"all {len(META['test_dates'])} test days present")
    check(r["seeds"] == CFG["seeds"], f"seeds {r['seeds']}")
    for day, row in r["days"].items():
        check(row["flows"] == CFG["data"]["per_day_test_size"] and len(row["per_seed"]) == len(CFG["seeds"]),
              f"{day}: {row['flows']:,} flows, {len(row['per_seed'])} seeds, macro-F1 {row['macro_f1']['mean']:.4f}")
    check(os.path.exists(f"{PRED}/cnn_per_day_preds.npz"), "per-day predictions saved")


if __name__ == "__main__":
    steps = {"rf": rf, "mlp": mlp, "cnn": cnn, "perday": perday, "mlp_ablation": mlp_ablation}
    which = sys.argv[1:] or ["all"]
    for w in (list(steps) if which == ["all"] else which):
        print(f"--- {w}")
        steps[w]()
    print(f"\n{'ALL CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED'}")
    sys.exit(1 if fails else 0)
