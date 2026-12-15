"""
scripts/check_training_outputs.py
Checks that a training step of docs/training_commands.md finished correctly. Prints OK / FAIL per check and exits 1
on any failure. It only reads files; nothing is written.

"Written after the data build" does not use file mtimes when it can avoid them (git clone / checkout resets mtimes):
if both the output and results/processed/meta.json are tracked and unmodified, the output's last commit must be a
strict descendant of meta.json's last commit (git commit order). An untracked file listed in
models/manifest.json -> artifact_sha256_hashes (e.g. the git-ignored models/rf.joblib) passes if its SHA-256 matches
and the manifest itself passes the git check. Otherwise (a run not yet committed, a locally modified file) it falls
back to comparing mtimes. Each check line names the method used.

  venv/bin/python scripts/check_training_outputs.py rf       # src/train_rf.py + scripts/rf_train_eval.py
  venv/bin/python scripts/check_training_outputs.py mlp      # src/update_mlp_final.py (5 seeds)
  venv/bin/python scripts/check_training_outputs.py cnn      # src/train_nn.py --model cnn, seeds 1-3
  venv/bin/python scripts/check_training_outputs.py perday   # scripts/eval_cnn_per_day.py
  venv/bin/python scripts/check_training_outputs.py mlp_ablation  # src/train_nn.py --model mlp_final, seeds 1-5
  venv/bin/python scripts/check_training_outputs.py all
"""
import json
import os
import subprocess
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


def _git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)
    return r.returncode, r.stdout.strip()


_commit_cache = {}


def clean_tracked_commit(path):
    """Last commit that changed `path` if it is tracked and unmodified in the working tree, else None."""
    if path not in _commit_cache:
        c = None
        if _git("ls-files", "--error-unmatch", "--", path)[0] == 0 and _git("diff", "--quiet", "HEAD", "--", path)[0] == 0:
            c = _git("log", "-1", "--format=%H", "--", path)[1] or None
        _commit_cache[path] = c
    return _commit_cache[path]


def written_after_data(path):
    """(ok, method): output produced after the current data build; git commit order, mtime only as a fallback."""
    data = f"{P}/meta.json"
    d, o = clean_tracked_commit(data), clean_tracked_commit(path)
    if d and o:
        ok = o != d and _git("merge-base", "--is-ancestor", d, o)[0] == 0
        return ok, f"git: committed in {o[:7]}, data build {d[:7]}"
    man = "models/manifest.json"
    want = json.load(open(man)).get("artifact_sha256_hashes", {}).get(path) if os.path.exists(man) else None
    if d and want:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        m_ok, m_how = written_after_data(man)
        return h.hexdigest() == want and m_ok, f"sha256 {'matches' if h.hexdigest() == want else 'DIFFERS from'} {man}, whose {m_how}"
    return os.path.getmtime(path) > os.path.getmtime(data), "mtime fallback: not a clean tracked file"


def check_after_data(path):
    ok, how = written_after_data(path)
    return check(ok, f"{path} written after the current data build ({how})")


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
    check_after_data(path)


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
    if check(os.path.exists("models/rf.joblib"), "models/rf.joblib exists (git-ignored; regenerate with scripts/rf_train_eval.py)"):
        check_after_data("models/rf.joblib")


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
            check_after_data(path)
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
            check_after_data(mpath)
        preds(f"{PRED}/{tag}_preds.npz")
        log = f"results/logs/{tag}_log.csv"
        if check(os.path.exists(log), f"epoch log seed {s} exists"):
            check_after_data(log)
        path = f"models/checkpoints/{tag}.pt"
        if check(os.path.exists(path), f"{path} exists"):
            ck = torch.load(path, map_location="cpu")
            check("state_dict" in ck and ck["config"]["model_type"] == "FlowMLPFinal"
                  and ck["config"]["num_classes"] == META["num_classes"] and ck["config"]["seed"] == s,
                  f"{path}: {ck['config'].get('model_type')} weights, {ck['config'].get('num_classes')} classes, seed {ck['config'].get('seed')}")
            check_after_data(path)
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
