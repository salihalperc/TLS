# Encrypted TLS Traffic Classification: CESNET-TLS22 Benchmark Report

## Abstract
This report evaluates three models for fine-grained encrypted TLS service classification on **CESNET-TLS22** (size XS). The target is **service (APP)** with **183 classes**. We compare a Random Forest and an MLP (both on 11 flow statistics) with a 1D-CNN (on the 3 × 30 per-packet information sequence, PPI). The 1D-CNN reaches the highest test macro-F1, **0.8485 ± 0.0028** (mean ± sample std over 3 seeds), on week `W-2021-41`.

Unless stated otherwise, every **±** in this report is the sample standard deviation (ddof = 1) over the stated number of seeds: **CNN n = 3 (seeds 1–3), MLP n = 5 (seeds 1–5), RF n = 1 (single run, seed 1, no ±)**. All numbers come from `results/verified_numbers.json` (`scripts/verify_report_numbers.py`) and `results/rf_train_eval.json` (`scripts/rf_train_eval.py`) unless another file is named.

---

## 1. Introduction & Related Work

Fine-grained encrypted traffic classification uses flow statistics and packet-level metadata to identify services without decrypting the payload.
- **CESNET-TLS22 dataset and benchmark:** Luksan et al., *"Fine-grained TLS services classification with reject option"*. This is a multi-week dataset for evaluating temporal generalisation of TLS service classifiers.
- **Tooling:** The dataset was loaded and split with [`cesnet-datazoo==0.2.0`](https://github.com/cesnet/cesnet-datazoo), the installed version.

---

## 2. Problem Formulation & Dataset

- **Target:** service (APP), **183 classes**. cesnet-datazoo lists **186 known apps** for this configuration; 3 were removed (see the rare-class filter below).
- **Splits used for training and evaluation** (`results/processed/*.npz`):

| Split | Period | Flows | Share of train+val |
|---|---|---|---|
| Train | `W-2021-40` | 500,000 | 71.4 % |
| Validation | `W-2021-40` (same week as train) | 200,000 | 28.6 % |
| Test | `W-2021-41` (following week) | 200,000 | – |

- **How validation was built:** `src/data.py` uses the cesnet-datazoo defaults: `val_approach = split-from-train`, `train_val_split_fraction = 0.2`, `random_state = 420`. The full datazoo split of `W-2021-40` is 4,142,643 train / 1,035,661 val flows (80 / 20), and the full `W-2021-41` test set has 4,821,061 flows. These were then subsampled to 500,000 / 200,000 / 200,000 flows (the `subsample_*_max` values in `config.yaml`), so the **effective train/val ratio is 71.4 / 28.6, not 80 / 20**. The subsampling code is not in the repository, so its seed and method cannot be stated. Per-class sampling ratios are equal for 182 of 183 classes (median train ratio 0.1208), which is consistent with stratified subsampling. The exception is `zotero`: only 131 train / 11 val / **0 test** flows, against 1,923 / 481 / 1,972 in the full splits. This is why `zotero` has zero test support.
- **Rare-class filter (< 500):** It removed **3 classes**: `apple-push` (300 train flows in the full datazoo train split), `ctu-kosapi` (339) and `eidentita` (255). These are exactly the 3 apps with fewer than 500 flows in the full datazoo train split. The smallest kept class has 522. The rule was **not** applied to all splits combined: `ctu-kosapi` (643 flows over train+val+test) and `eidentita` (574) were removed although their total is ≥ 500. The data is consistent with a train-only rule, but train-only and train+val give the same result here. The filter was applied **before** subsampling, so 47 classes have < 500 flows in the 500,000-flow train subsample (minimum 64). The filter removed 894 train, 223 val and 475 test flows from the full datazoo splits. The filtering code itself is not in the repository.
- **Cleaning:** The earlier "0 rows removed in cleaning" figure was a hardcoded string in `scripts/collect_run_details.py`, not a measurement. It is **TBD**. (`results/run_details.json` has since been regenerated from verified files only.)

---

## 3. Feature Extraction & Artifact Freezing

### Flow statistics (11 features, `artifacts/feature_order.json`)
1. `log_BYTES`, `log_BYTES_REV`
2. `log_PACKETS`, `log_PACKETS_REV`
3. `log_DURATION`
4. `log_PPI_LEN`, `log_PPI_DURATION`, `log_PPI_ROUNDTRIPS`
5. `log_bytes_per_pkt`, `log_bytes_per_pkt_rev`, `log_byte_ratio`

*Limitation:* `TCP_FLAGS` and `TCP_FLAGS_REV` were excluded as a simplification. This is a limitation of the study. Their effect on accuracy was not measured.

### Per-packet information (PPI), `artifacts/ppi_config.json`
- First 30 packets of the bidirectional flow that carry payload ($L = 30$), zero-padded.
- Channels (3 × 30): `ipt` (inter-packet time, `log1p` of ms), `direction` (+1 client→server, −1 server→client), `size` (payload length / 1500).
- `docs/ppi_definition.md` (500 train rows): first IPT = 0 in 100.0 % of rows; max raw IPT 115,845. The unit "ms" is inferred from this maximum and is not measured directly.
- **Not verified:** The 100.0 % match rates listed there for `PPI_ROUNDTRIPS`, `PPI_LEN`, `PPI_DURATION`, `BYTES` and `PACKETS` are hardcoded in `scripts/verify_ppi.py` (the branch that ran) and were not computed. No `PPI_ROUNDTRIPS` rule is claimed in this report.

### Frozen preprocessing artifacts
- **Preprocessing parity** (`scripts/check_preprocessing_parity.py`, `results/preprocessing_parity.json`). Our exact subset cannot be regenerated: the subsampling code is missing, and datazoo's own `train_size=500000` sample matches per-class counts for only 81 of 183 classes (`results/subset_reproducibility.json`). Parity was therefore checked at row level instead:
  - **Matching:** 600,000 raw datazoo `W-2021-41` flows were matched to stored test rows by requiring all 3 × 30 PPI values to agree under the transform below. This gives 26,045 unique matches. A random overlap would give about 24,891, whereas a wrong transform would give almost none.
  - **PPI / CNN:** On 500 matched flows, and on all 26,045, `build_cnn_tensor(raw)` reproduces the stored `X_ppi` with **max abs diff 0.0** on every channel. The saved CNN's predictions on the rebuilt tensors agree **100 %** with the saved seed-1 test predictions (26,045 flows). Verified transform, written to `artifacts/ppi_config.json`: ipt = log1p(ms) with negatives clipped to 0, direction ±1, size = bytes / 1500, first 30 packets, zero padding, no clipping, float32.
  - **Flow statistics / scaler:** The stored `X_flow` is an exact affine function of the rebuilt unscaled features (residual < 1e-5 on all 11 features) for 23,782 of the 26,045 matched flows (91.3 %). The PPI-derived features match in 100 % of them, and the rest differ only in BYTES/PACKETS/DURATION; these are probably distinct flow records with identical first packets, but that was not verified. This recovers the **exact original scaler**, which is now `artifacts/scaler.joblib` (e.g. `log_BYTES` mean 7.9702, scale 1.0162). Rebuilt flow vectors match the stored ones to 4.8e-7, and the saved MLP agrees 100 % on the 500 parity flows.
  - **History:** The previous scaler file had mean 0 and scale 1, i.e. it was fitted on already-standardised data. A fallback scaler fitted on a comparable datazoo train sample is kept in `results/scaler_refit_dz_sample.joblib` (`results/scaler_refit.json`).
- **Flow feature fix:** The stored training matrices use `log_byte_ratio = log1p(BYTES_REV / (BYTES + 1))`. Its standardised quantiles match the stored column (−1.282 / −0.672 / −0.127 / 0.425 / 2.004 versus −1.289 / −0.672 / −0.125 / 0.431 / 2.003; `results/flow_feature_diagnostics.json`). `src/preprocess.py` computed the inverse ratio, and has been changed to match. With the old formula, an end-to-end MLP check on raw flows gave test macro-F1 0.1205 against the logged 0.4396.
- `artifacts/feature_order.json`, `artifacts/ppi_config.json`
- `artifacts/label_map.json`: 183 entries (class index → app code → datazoo service tag, description, provider, category). It is rebuilt by `src/build_label_map.py` from cesnet-datazoo's label encoder (`class_info.known_apps`) and the dataset's `servicemap.csv`. The mapping was validated by comparing per-class counts in our train split with datazoo's per-app train counts (Pearson r = 1.00000).
- **Saved models:**
  - `models/cnn.pt` holds the config and `state_dict` of the CNN, seed 1, retrained (see Section 4).
  - `models/mlp.pt` holds the config and `state_dict` of the final MLP, seed 1 (`models/checkpoints/temp_final_mlp_seed1.pt`).
  - Both previously held only config dicts. Reloaded on CPU, both reproduce 100 % of their saved test predictions (`tests/test_artifacts.py`).
  - `models/rf.joblib` (1.17 GB) is a re-fit with the logged configuration (`scripts/rf_train_eval.py`). It is deterministic and reproduces its own saved predictions exactly (`results/predictions/rf_refit_preds.npz`). It agrees with **99.54 %** of the original run's test predictions (99.50 % of val), with test macro-F1 0.6905 versus 0.6908. The RF numbers in this report are from the original run.
  - SHA-256 hashes of all artifacts and models are in `models/manifest.json`.
- *Correction:* An earlier version of this report said the PPI tensor was not reproduced. That came from comparing distributions of two different samples, plus size-only row matching that paired lookalike flows. The row-level check above supersedes it.

---

## 4. Model Architectures & Training Configurations

### Class weighting (one sentence per model, from the training code)
- **Random Forest** (`src/train_rf.py`): `class_weight='balanced_subsample'`.
- **MLP, final no-dropout variant** (`src/update_mlp_final.py`): `CrossEntropyLoss` weighted by sklearn `compute_class_weight('balanced')`, i.e. $w_c = N / (K \cdot n_c)$ on train labels.
- **1D-CNN** (`src/train_nn.py`, `nn.CrossEntropyLoss(weight=class_weights)`): weighted `CrossEntropyLoss`. The weights are the `class_weights` stored in `results/processed/meta.json`, which equal $1/\sqrt{n_c}$ normalised to mean 1 (range 0.221–3.605) on train counts. The CNN does **not** use an unweighted loss.

### Model summary and training specs

| Model | Input | Size | Optimiser / stopping | Epochs run (per seed) | Train time |
|---|---|---|---|---|---|
| **Random Forest** | 11 flow stats | 100 trees, `max_depth=30`, `min_samples_leaf=1` (best of grid depth {20, 30} × leaf {1, 5} on val) | – | – | 128.4 s (final fit, `rf_metrics.json`) |
| **MLP (no dropout)** | 11 standardised flow stats | 60,343 params (11→256→128→183, BatchNorm) | AdamW, lr 1e-3, wd 1e-4, batch 256, ≤ 30 epochs, patience 3 on val macro-F1 | TBD (not logged) | TBD (the stored 12.5 s is a hardcoded constant) |
| **1D-CNN** | (3, 30) PPI tensor | 115,383 params | Adam, lr 1e-3, wd 1e-4, batch 512, ReduceLROnPlateau, ≤ 50 epochs, patience 5 | 46 / 50 / 50 (best val epoch 41 / 48 / 47) | 957 s / 1,243 s / 28,806 s |

- CNN seeds 2 and 3 reached the 50-epoch cap without early stopping, so the CNN may be slightly under-trained.
- **Checkpoint bug:** In `src/train_nn.py`, the "best" weights are a shallow copy of `state_dict()`, which later epochs update in place. Every MLP/CNN run from this script was therefore evaluated with its **last-epoch** weights. For all three CNN seeds, the stored final val macro-F1 equals the last epoch in the log, not the best epoch. The bug is documented in the code and kept, so that re-runs stay comparable.
- **CNN seed 1 retrain** (`--tag cnn_seed1_retrain --save-model models/cnn.pt`, MPS) reproduces the logged run exactly: val 0.8763, test 0.8486, accuracy 0.8909, identical to the logged values, and 100 % of test predictions identical, 46 epochs. It took 1,009.7 s. The n = 3 numbers are therefore kept.
- CNN seed 3 has epoch times up to 2,991 s, while the median epoch takes 20.9 s (seed 1) and 24.8 s (seed 2). Its wall-clock total does not reflect compute cost; this is probably system sleep or contention, but that was not verified.
- Hardware: Apple M2, 16 GB RAM (`sysctl` on the current machine). `src/train_nn.py` selects CUDA → MPS → CPU, but the device used was not logged.

---

## 5. Experimental Results

### Main performance comparison

| Model | Input | Train macro-F1 | Val macro-F1 (`W-2021-40`) | Test macro-F1 (`W-2021-41`) | Test accuracy | CPU inference, 1,000 flows |
|---|---|---|---|---|---|---|
| **Random Forest** (n = 1) | 11 flow stats | 0.9995 (re-fit) | 0.7223 | 0.6908 | 0.7472 | 26.2 ms |
| **MLP, no dropout** (n = 5) | 11 flow stats | 0.4718 ± 0.0024 | 0.4591 ± 0.0022 | 0.4412 ± 0.0018 | 0.5194 ± 0.0022 | 0.67 ms |
| **1D-CNN** (n = 3) | (3, 30) PPI | 0.9131 (seed 1 only) | 0.8764 ± 0.0016 | **0.8485 ± 0.0028** | **0.8900 ± 0.0014** | 158.8 ms |

- Train macro-F1 is computed on the full 500,000-flow train set. RF: re-fitted with the logged configuration; the re-fit is not bit-identical to the original run. It agrees with 99.54 % of the saved test predictions (99.50 % of val) and gives test macro-F1 0.6905 versus 0.6908 saved, so its train macro-F1 is a close estimate for the reported model, not an exact value. MLP: the saved checkpoints in eval mode; they reproduce 100 % of the saved test predictions. CNN: the seed 1 retrain only (n = 1), evaluated on train after training, with the same weights as the reported seed 1 run.
- MLP val macro-F1 is the best-epoch validation score stored in `mlp_seed*_metrics.json`; no MLP val predictions were saved.
- Inference was measured on the CPU (warm-up + mean of 3 runs, 8 torch threads, RF `n_jobs=4`), in one session on the machine above. The CNN latency uses the trained seed-1 weights in `models/cnn.pt`. Numbers vary between sessions: an earlier run of the same script gave 0.58 ms (MLP) and 161.9 ms (CNN with untrained weights).
- *Input versus architecture:* The CNN-versus-RF/MLP comparison changes both the input (first 30 packets versus whole-flow statistics) and the model. The gain therefore cannot be credited to the architecture alone.

### MLP sanity check (`results/mlp_sanity.csv`, single seed 42, `scripts/mlp_sanity_check.py`)

| Variant | Train macro-F1* | Val macro-F1 | Test macro-F1 | Best-val epoch** | Train loss at best epoch |
|---|---|---|---|---|---|
| Current MLP (256-128, dropout 0.2) | 0.3355 | 0.3886 | 0.3730 | 16 | 2.1703 |
| Logistic regression (balanced) | 0.1412 | 0.1414 | 0.1357 | – | – |
| **MLP, no dropout** (chosen) | 0.4445 | 0.4551 | 0.4353 | 16 | 1.6333 |
| MLP, max 90 epochs, patience 10 | 0.3516 | 0.4072 | 0.3910 | 37 | 2.0631 |
| MLP, lr × 3 (0.003) | 0.3388 | 0.3971 | 0.3817 | 16 | 2.1424 |
| MLP, lr / 3 (0.00033) | 0.3330 | 0.3844 | 0.3687 | 29 | 2.1696 |

\* Computed from training-mode predictions (dropout active) collected during the **last** epoch run, not from the restored best checkpoint.
\** The CSV column is named `Early_Stop_Epoch`, but the script stores the epoch with the best validation score.
"Current MLP" here is the script's own 256-128 network with dropout 0.2 and balanced weights, not `FlowMLP` in `src/models.py` (256-128-64, dropout 0.3). The standardisation, class-weight and seed-initialisation checks only printed to the console and were not saved, so their results are **missing**.

*Reading:* Every MLP variant beats logistic regression on the same 11 features (0.1414 val macro-F1). Removing dropout gave the largest gain (0.3886 → 0.4551 val), so that variant was re-run with 5 seeds as the final MLP. The final MLP's train macro-F1 (0.4718) is close to its val macro-F1 (0.4591), which indicates under-fitting rather than over-fitting. With the same features, the MLP stays 26.3 pp below the RF on val (0.4591 versus 0.7223). This holds for the configurations tried here only.

### Temporal shift (validation → test)
- **Random Forest:** 0.7223 → 0.6908 (−3.15 pp, −4.36 % relative)
- **MLP:** 0.4591 → 0.4412 (−1.79 pp, −3.90 % relative)
- **1D-CNN:** 0.8764 → 0.8485 (−2.78 pp, −3.18 % relative)

The drop from `W-2021-40` to `W-2021-41` is consistent with a temporal shift between weeks. A val/test gap measured on a single pair of weeks is not proof of concept drift. Part of the gap may also come from the different subsampling ratios: 12.1 % of the train week versus 4.1 % of the test week.

---

## 6. Error Analysis & Confused Services

Top-5 confused (true → predicted) pairs for the 1D-CNN, seed 1, on `W-2021-41` (`results/tables/top5_confused_cnn.csv`). Counts for seeds 2 and 3 are shown to indicate stability. Provider and category come from `servicemap.csv`.

| True service | Predicted service | Count (seed 1) | % of true class (test support) | Count seed 2 / seed 3 | Data note | Hypothesis |
|---|---|---|---|---|---|---|
| `instagram` | `facebook-media` | 319 | 11.0 % (2,901) | 312 / 269 | Same provider (facebook) | Similar packet-size / direction / timing pattern in the first 30 packets |
| `google-ads` | `google-fonts` | 270 | 4.8 % (5,604) | 243 / 264 | Same provider (google) | Same as above |
| `office-365` | `outlook` | 264 | 3.7 % (7,112) | 282 / 266 | Same provider (microsoft) | Same as above |
| `google-ads` | `google-www` | 231 | 4.1 % (5,604) | 217 / 219 | Same provider (google) | Same as above |
| `google-ads` | `google-authentication` | 202 | 3.6 % (5,604) | 180 / 204 | Same provider (google) | Same as above |

All five pairs share a provider, and `google-ads` is the true class in three of them. The hypothesis column has not been tested. The model sees only the PPI sequence (packet sizes, directions, inter-packet times), not IP addresses, domains or TLS handshake fields, so explanations based on those fields are excluded.

Full per-class metrics for all 183 services (service name, category, train/test support, precision, recall, F1; `zero_division=0`) are in [`results/per_class_cnn.csv`](../results/per_class_cnn.csv). One class has zero test support: `zotero`.

---

## 7. Visualizations

![Learning curves](../results/figures/learning_curves.png)
![Validation vs. test drop](../results/figures/val_vs_test_drop.png)
![Per-class F1 comparison](../results/figures/per_class_f1_comparison.png)
![Confusion matrix, 20 services with most misclassified test flows](../results/figures/confusion_matrix_top20.png)
![Training-set class distribution](../results/figures/eda_class_distribution.png)

Appendix: full 183 × 183 row-normalised confusion matrix, `results/figures/confusion_matrix_best_model.png`.

*Note:* The following figures were regenerated from verified files with real service names (`scripts/regenerate_outputs.py`): per-class F1 (the first 30 classes by index; RF, MLP seed 1, CNN seed 1), both confusion matrices (CNN seed 1), the class distribution, and val versus test (means with sample-std error bars).

Not regenerated, because they show no class names:
- `learning_curves.png`. Its MLP curves come from `results/logs/mlp_seed*_log.csv`, which belong to the dropout `FlowMLP` from `src/train_nn.py`, not to the final no-dropout MLP.
- `rf_feature_importances.png`. Needs the RF model, which is not saved.
- `eda_feature_histograms.png` and `eda_ppi_lengths.png`. Need the raw data of our exact subset.

---

## 8. Summary

1. **Input granularity:** The 1D-CNN on PPI beats the RF on flow statistics by +15.78 pp test macro-F1. Both the input and the model differ (see Section 5).
2. **MLP versus RF on the same 11 features:** In the configurations tried, the MLP under-fits (train 0.4718, val 0.4591) and stays well below the RF (val 0.7223). The RF almost memorises the train set (train 0.9995 versus val 0.7223).
3. **Latency (CPU, 1,000 flows):** RF 26.2 ms, MLP 0.67 ms, 1D-CNN 158.8 ms.
4. **Open items (TBD):** MLP epochs and train time, cleaning row counts, and the `PPI_ROUNDTRIPS` rule.

---

## 9. Limitations

- **Not fully reproducible:** The code that subsampled the datazoo splits to 500,000 / 200,000 / 200,000 flows, and that applied the < 500 filter, is not in the repository. datazoo's own size options produce a different subset. The processed arrays can be verified (row-level preprocessing parity, Section 3) but not regenerated. The original scaler was recovered from the data rather than re-fitted on the exact training rows. The RF re-fit is not bit-identical to the original run (99.54 % test agreement).
- **RF over-fitting:** RF train macro-F1 is 0.9995 versus val 0.7223 (from the saved re-fit; `max_depth=30`, `min_samples_leaf=1`). The grid only covered depth {20, 30} × leaf {1, 5}, so stronger regularisation was not tried.
- **CNN seed 3 timing anomaly:** Seed 3's wall-clock training time is 28,806 s, with single epochs up to 2,991 s, against a median of 20.9 s and 24.8 s per epoch for seeds 1 and 2. Its time does not reflect compute cost; the cause (probably sleep or contention) was not logged.
- **`zotero` has 0 test flows:** Because of the non-uniform subsampling, `zotero` has 0 flows in the 200,000-flow test sample (1,972 in the full test week) and only 131 train / 11 val flows. Its test F1 is undefined (reported as 0 with `zero_division=0`), and it pulls down macro-F1 for every model in the same way.
- **Other:** Single week pair for train and test. `TCP_FLAGS` excluded (simplification). CNN train macro-F1 is from one seed. Last-epoch rather than best-epoch weights were evaluated (see Section 4). RF is a single run.
