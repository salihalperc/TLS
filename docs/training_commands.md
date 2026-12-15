# Training commands (step 5, chronological split)

**Status (Dec 11):** run once at code commit 25b1b0d (`results/logs/stdout/commit.txt`); all checks passed; outputs
committed (1aa4737, logs 6be1669). Measured times: `results/verified_numbers.json` → `metrics.*.train_time_sec`,
`results/rf_train_eval.json`. The runtime estimates below were made before that run, from the archived run.
Re-running any command overwrites the committed outputs of that step.

Run from the repository root on branch `chrono-val`, **one command at a time, in this order** (parallel runs would
distort the measured training times that go into the report). After each step run its check; continue only if it ends
with `ALL CHECKS PASSED`.

Before starting:

```bash
cd ~/Projects/TLS
git branch --show-current                          # chrono-val
set -o pipefail
git status --short                                 # only results/logs/ may be untracked
venv/bin/python -u tests/test_fit_on_train.py      # 6/6 passed: the data build is the committed one
mkdir -p results/logs/stdout
git rev-parse HEAD > results/logs/stdout/commit.txt
```

- `set -o pipefail` applies only to the current terminal window: run every command below in that same window.

- Keep the laptop on the power adapter with the lid open. This Mac's power settings put the system to sleep after
  1 minute (`pmset -g`: `sleep 1`); every command below runs under `caffeinate -dims`, which prevents sleep while it
  runs. (The archived run's CNN seed 3 took 28,806 s with a median epoch of 160 s against 21-25 s for seeds 1-2,
  `results/archive_random_val/logs/cnn_seed{1,2,3}_log.csv` - most likely sleep or App Nap.)
- Runtimes below are estimates from the archived random-split run on this laptop (sources given); the new run measures
  its own times.
- Each command also writes its console output to `results/logs/stdout/`.

## 1. Random forest: grid search + final fit, then deterministic re-fit and save

```bash
caffeinate -dims venv/bin/python -u src/train_rf.py 2>&1 | tee results/logs/stdout/train_rf.log
caffeinate -dims venv/bin/python -u scripts/rf_train_eval.py 2>&1 | tee results/logs/stdout/rf_train_eval.log
venv/bin/python -u scripts/check_training_outputs.py rf
```

- **Runtime:** ≈ 10 min for `train_rf.py` (4 grid fits {max_depth 20, 30} × {min_samples_leaf 1, 5} + final fit;
  archived final fit 128 s, `results/archive_random_val/predictions/rf_metrics.json` → `train_time_sec`) and
  ≈ 5 min for `rf_train_eval.py` (archived: fit 101 s, save 70 s, `results/archive_random_val/rf_train_eval.json`).
- **Writes:** `results/predictions/rf_metrics.json`, `rf_preds.npz` (labels only), `results/figures/rf_feature_importances.png`;
  then `models/rf.joblib` (~1.2 GB, git-ignored), `results/rf_train_eval.json`, `results/predictions/rf_refit_preds.npz`.
- **Check:** the re-fit must reproduce `train_rf.py`'s predictions exactly (fraction 1.0), use the grid's best params,
  and the files must be newer than the data build.

## 2. MLP: final configuration, 5 seeds

```bash
caffeinate -dims venv/bin/python -u src/update_mlp_final.py 2>&1 | tee results/logs/stdout/mlp_final.log
venv/bin/python -u scripts/check_training_outputs.py mlp
```

- **Stopping rule:** same as the CNN, read from `config.yaml`: ≤ 50 epochs (`nn.epochs`), early stop after 5 epochs
  without validation macro-F1 improvement (`nn.patience_es`). Previously hardcoded as 30 / 3.
- **Runtime:** worst case (no early stop) 5 seeds × 50 epochs; at the archived median 8.8 s per epoch that is ≈ 37 min,
  and likely more, since this script uses batch size 256 (twice the optimizer steps per epoch). Basis: the archived
  `train_nn.py` MLP at batch size 512 (`results/archive_random_val/logs/mlp_seed1_log.csv`, median `epoch_time`
  8.79 s over 50 epochs). Not measured before: the archived `train_time_sec: 12.5` was a typed constant, now replaced
  by a measurement.
- **Writes (per seed s = 1..5):** `models/checkpoints/temp_final_mlp_seed{s}.pt`, `results/predictions/mlp_seed{s}_preds.npz`
  (labels only, val + test), `results/predictions/mlp_seed{s}_metrics.json` (measured `train_time_sec`, `epochs_run`,
  `best_val_epoch`, and the stopping rule used: `max_epochs`, `patience_es`), `results/logs/mlp_final_seed{s}_log.csv`.
- **Check:** 5 metrics files with a measured time, label-only predictions aligned with `results/processed`, checkpoints, logs.

## 3. CNN: seeds 1, 2, 3 (weights + label-only predictions)

```bash
caffeinate -dims venv/bin/python -u src/train_nn.py --model cnn --seed 1 --tag cnn_seed1 --save-model models/cnn_seed1.pt 2>&1 | tee results/logs/stdout/cnn_seed1.log
caffeinate -dims venv/bin/python -u src/train_nn.py --model cnn --seed 2 --tag cnn_seed2 --save-model models/cnn_seed2.pt 2>&1 | tee results/logs/stdout/cnn_seed2.log
caffeinate -dims venv/bin/python -u src/train_nn.py --model cnn --seed 3 --tag cnn_seed3 --save-model models/cnn_seed3.pt 2>&1 | tee results/logs/stdout/cnn_seed3.log
venv/bin/python -u scripts/check_training_outputs.py cnn
```

- **Runtime:** ≈ 17-22 min per seed, ≈ 1 h for three (archived seeds 1-2: 957 s and 1,243 s,
  `results/archive_random_val/verified_numbers.json` → `metrics.cnn.train_time_sec_per_seed`; plus a final pass over
  the 500,000 train flows for train macro-F1).
- **Writes (per seed):** `models/cnn_seed{s}.pt` (config + state_dict), `results/predictions/cnn_seed{s}_preds.npz`
  (labels only), `cnn_seed{s}_metrics.json` (now with `best_val_epoch` and `evaluated_weights`: the best-validation
  epoch is evaluated, the shallow-copy bug is fixed), `results/logs/cnn_seed{s}_log.csv`.
- **Check:** all three seeds present, weights load with 183 classes and the right seed, best epoch ≤ epochs run.
- `models/cnn.pt` (the demo model) is **not** touched here; it is a copy of `models/cnn_seed1.pt` (seed 1 fixed in advance),
  made in step 7 together with the new artifacts (`scripts/update_manifest.py` then refreshes `models/mlp.pt` and the manifest).

## 4. Per-day CNN evaluation on W-2021-41

```bash
caffeinate -dims venv/bin/python -u scripts/eval_cnn_per_day.py 2>&1 | tee results/logs/stdout/eval_cnn_per_day.log
venv/bin/python -u scripts/check_training_outputs.py perday
```

- **Runtime:** ≈ 10-15 min (estimate: 7 days × 200,000 flows loaded from datazoo + 3 CNN forward passes each; the
  smoke test with 2,000 flows per day took 2-4 s per day).
- **Writes:** `results/cnn_per_day_test.json` (per day: flows, classes present, macro-F1 / accuracy / weighted F1 per
  seed, mean ± std), `results/predictions/cnn_per_day_preds.npz` (labels only).
- **Check:** 7 days, 200,000 flows each, 3 seeds.

## 5. MLP ablation (CNN training settings)

**Status (Dec 15):** run by the user at code commit 7960fa5 (`results/logs/stdout/mlp_ablation_commit.txt`); check passed;
outputs committed in 1fd7a1b. Measured times: `results/verified_numbers.json` → `metrics.mlp_cnnsettings`.

The final MLP architecture (`FlowMLPFinal`, no dropout, imported from `src/update_mlp_final.py`) on the 11 standardised
flow features, trained by `src/train_nn.py --model mlp_final` with exactly the CNN path's settings (Adam, `nn.lr`,
`nn.weight_decay`, ReduceLROnPlateau with `nn.patience_lr`, `nn.batch_size` for train/val/test, `meta.json` class
weights 1/sqrt(n_c), stopping rule from `config.yaml`, deep-copied best weights, train macro-F1 on all train flows).
So MLP ablation vs CNN differs only in input + architecture, and MLP final vs MLP ablation only in training settings
(table "Known differences" below). Pre-registered (`docs/status.md`): the main-table MLP stays the final MLP; the
ablation is reported in a separate table whatever its result; seeds 1-5; no further tuning.

Run on branch `mlp-ablation` in the same terminal setup as above (`set -o pipefail`):

```bash
git rev-parse HEAD > results/logs/stdout/mlp_ablation_commit.txt
caffeinate -dims venv/bin/python -u src/train_nn.py --model mlp_final --seed 1 --tag mlp_cnnsettings_seed1 --save-model models/checkpoints/mlp_cnnsettings_seed1.pt 2>&1 | tee -a results/logs/stdout/mlp_cnnsettings_seed1.log
caffeinate -dims venv/bin/python -u src/train_nn.py --model mlp_final --seed 2 --tag mlp_cnnsettings_seed2 --save-model models/checkpoints/mlp_cnnsettings_seed2.pt 2>&1 | tee -a results/logs/stdout/mlp_cnnsettings_seed2.log
caffeinate -dims venv/bin/python -u src/train_nn.py --model mlp_final --seed 3 --tag mlp_cnnsettings_seed3 --save-model models/checkpoints/mlp_cnnsettings_seed3.pt 2>&1 | tee -a results/logs/stdout/mlp_cnnsettings_seed3.log
caffeinate -dims venv/bin/python -u src/train_nn.py --model mlp_final --seed 4 --tag mlp_cnnsettings_seed4 --save-model models/checkpoints/mlp_cnnsettings_seed4.pt 2>&1 | tee -a results/logs/stdout/mlp_cnnsettings_seed4.log
caffeinate -dims venv/bin/python -u src/train_nn.py --model mlp_final --seed 5 --tag mlp_cnnsettings_seed5 --save-model models/checkpoints/mlp_cnnsettings_seed5.pt 2>&1 | tee -a results/logs/stdout/mlp_cnnsettings_seed5.log
venv/bin/python -u scripts/check_training_outputs.py mlp_ablation
```

- **No overwrite:** `--model mlp_final` exits before loading data if any of its four output files exists. `tee -a`
  appends, so a refused re-run does not erase an earlier stdout log. The commit goes to `mlp_ablation_commit.txt`,
  not `commit.txt` (step 5's record).
- **Runtime estimate** (from the MLP final logs, `results/logs/mlp_final_seed{1..5}_log.csv` → `epoch_time`, and
  `results/predictions/mlp_seed{1..5}_metrics.json` → `train_time_sec`, `epochs_run`): median epoch 10.04-10.74 s at
  batch size 256; the ablation uses 512 (half the optimizer steps), so its epochs are probably shorter.
  - Lowest (earliest stop, patience 5): 5 seeds × 6 epochs × 10.04 s ≈ 301 s ≈ 5 min.
  - Same epoch counts as the MLP final run (29 + 34 + 32 + 35 + 29 = 159 epochs): sum of `train_time_sec`
    314.0 + 349.3 + 331.2 + 357.1 + 310.5 = 1,662 s ≈ 28 min.
  - Worst case (no early stop; the LR scheduler can keep validation F1 rising, as for the CNN): 5 × 50 × 10.74 s
    ≈ 2,685 s ≈ 45 min.
  - Plus per seed one evaluation pass over 500k train + 200k val + 200k test flows (seconds for this model).
  Plan for ≈ 5-45 min, ≈ 28 min likely. This exceeds the 5-min limit for runs Claude may start without asking
  (`docs/status.md` "Never do"), so the user starts these commands.
- **Writes (per seed s = 1..5):** `results/predictions/mlp_cnnsettings_seed{s}_preds.npz` (labels only, val + test),
  `results/predictions/mlp_cnnsettings_seed{s}_metrics.json` (`device`, `epochs_run`, `best_val_epoch`,
  `train_time_sec`, `train_macro_f1`, ...), `results/logs/mlp_cnnsettings_seed{s}_log.csv`,
  `models/checkpoints/mlp_cnnsettings_seed{s}.pt` (config `model_type: FlowMLPFinal` + state_dict).
- **Check:** all 5 seeds present, labels aligned with `results/processed`, metrics/log/checkpoint written after the
  data build, checkpoint is `FlowMLPFinal` with 183 classes and the right seed, best epoch ≤ epochs run.
- Nothing in `verify_report_numbers.py`, the manifest, the report or the demo reads these files (phase 1 = code only).

## Known differences between MLP and CNN training

The stopping rule (max epochs `nn.epochs`, patience `nn.patience_es`, improvement test `val_f1 > best_val_f1`) is now
identical for both models and read from `config.yaml`. The remaining differences are kept as they are:

| Item | MLP (`src/update_mlp_final.py`) | CNN (`src/train_nn.py`) |
|---|---|---|
| Batch size | 256 train (:75), 512 val/test (:76-77), hardcoded | `nn.batch_size` = 512 for train/val/test (:84-87) |
| Optimizer / weight decay | AdamW, lr 0.001, wd 1e-4 (decoupled), hardcoded (:89) | Adam, `nn.lr` 0.001, `nn.weight_decay` 1e-4 (L2 in the gradient) (:90) |
| LR scheduler | none | ReduceLROnPlateau, mode max, factor 0.5, patience `nn.patience_lr` = 2 (:91-93, stepped at :137) |
| Loss weighting | CrossEntropyLoss, sklearn `compute_class_weight("balanced")` = N/(K·n_c) on `y_train` (:72, :88) | CrossEntropyLoss, `meta.json` `class_weights` = 1/sqrt(n_c), mean 1 (:63, :89; `src/preprocess.py:207`) |
| Best weights | best-validation `state_dict` saved to disk with `torch.save` (:122), reloaded before evaluation (:132) | deep copy in memory (:158), restored before evaluation (:176) |

## Total

Estimate, from the archived runtimes cited in each section (the new run measures its own times):

| Step | Low | High |
|---|---|---|
| 1. RF | 15 min (≈ 10 + ≈ 5) | 15 min |
| 2. MLP | 5 seeds × 6 epochs (earliest stop with patience 5) × 8.79 s ≈ 264 s ≈ 4 min | worst case 5 seeds × 50 epochs × 8.79 s ≈ 2,198 s ≈ 37 min; ≈ 73 min if batch size 256 doubles the epoch time |
| 3. CNN | 3 × 17 min = 51 min | 3 × 22 min = 66 min |
| 4. Per-day | 10 min | 15 min |
| **Total** | **≈ 80 min ≈ 1.3 h** | **≈ 133 min ≈ 2.2 h (≈ 169 min ≈ 2.8 h with the doubled MLP epoch time)** |

So plan for ≈ 1.3-2.8 h. Final check of everything:

```bash
venv/bin/python -u scripts/check_training_outputs.py all
```

After training: `scripts/verify_report_numbers.py --with-datazoo`, `scripts/update_manifest.py`,
`scripts/check_preprocessing_parity.py`, `scripts/check_demo_ppi_facts.py`, `scripts/regenerate_outputs.py`,
`scripts/update_readme_results.py` (order and details: `docs/status.md`, steps 6-8).

If a command fails, keep its log in `results/logs/stdout/` and do not re-run later steps; re-running a step overwrites
only that step's files.
