# Encrypted TLS Service Classification on CESNET-TLS22 with a Chronological Validation Split

## Abstract
We compare three models for fine-grained classification of encrypted TLS-over-TCP flows on **CESNET-TLS22** (size XS). The target is the **service (APP)**, with **183 classes**. A Random Forest and an MLP use 11 flow statistics; a 1D-CNN uses the per-packet information (PPI) of the first 30 packets carrying payload (3 × 30). Training uses Monday–Saturday of week `W-2021-40`, validation uses the following Sunday (2021-10-10), and testing uses the next week, `W-2021-41`. The 1D-CNN reaches the highest test macro-F1, **0.8565 ± 0.0050** (n = 3 seeds). The RF reaches 0.6909 (n = 1) and the MLP 0.4470 ± 0.0035 (n = 5). Because the CNN differs from the other two models in both input and training settings, the gain cannot be credited to the architecture alone (Section 4.3).

**Conventions.** Every **±** is the sample standard deviation (ddof = 1) over seeds: **CNN n = 3 (seeds 1–3), MLP n = 5 (seeds 1–5), RF n = 1 (seed 1, no ±)**. "pp" means percentage points of macro-F1. Unless another file is named, numbers come from `results/verified_numbers.json` (written by `scripts/verify_report_numbers.py`); RF train macro-F1 comes from `results/rf_train_eval.json` (written by `scripts/rf_train_eval.py`). Every file is regenerated from code; nothing is typed in by hand.

---

## 1. Introduction

Encrypted traffic classification identifies the service behind a flow from metadata (packet sizes, directions, timing, flow statistics) without decrypting the payload. In this project the TLS Server Name Indication (SNI) is never a model input.

## 2. Related Work

- **Dataset and benchmark:** J. Luxemburk and T. Čejka, *Fine-grained TLS services classification with reject option*, arXiv:2202.11984. The paper introduces the CESNET-TLS22 dataset of TLS-over-TCP flows from the CESNET backbone, with service labels, per-packet information and flow statistics, and evaluates service classifiers over time.
- **Data:** CESNET-TLS22, Zenodo record 7730771 (DOI 10.5281/zenodo.7730771), CC BY 4.0.
- **Tooling:** `cesnet-datazoo` 0.2.0 (`results/verified_numbers.json` → `environment.versions.cesnet-datazoo`). It loads the dataset, builds the time-based splits and the label encoder, and applies the rare-class filter.

---

## 3. Problem Formulation and Dataset

### 3.1 Target and classes
- **Target: service (APP).** The labels are the dataset's service tags (e.g. `youtube`, `office-365`, `google-ads`), one class per service. Service *categories* are reported for analysis only and are never the prediction target.
- **183 classes** (`splits.num_classes`). The training dates contain 191 apps (`datazoo.apps_on_train_dates`). Eight apps were removed by the rare-class rule (Section 3.3).
- **Categories:** the 183 services belong to **21 categories** (`categories.n_categories`, from `category_name` in the label map), for example *Other services and APIs* 34, *Streaming media* 16, *Analytics & Telemetry* 14, *Antivirus* 14 and *Virtual assistant* 1 (`categories.classes_per_category`).
- All reported class names are service names from `artifacts/label_map.json`, which is a copy of `results/processed/label_map.json` from this build.

### 3.2 Chronological splits (`config.yaml` → `data`, `src/data.py`)

| Split | Dates | Flows used | Full flows on these dates (kept classes) | Sampling share |
|---|---|---|---|---|
| Train | `W-2021-40` Mon–Sat, 2021-10-04 … 2021-10-09 | 500,000 | 4,701,443 | 10.6 % (median per class; min 9.2 %, max 12.4 %) |
| Validation | Sun 2021-10-10 (datazoo `VALIDATION_DATES`) | 200,000 | 475,744 | 42.0 % |
| Test | `W-2021-41`, 2021-10-11 … 2021-10-17 | 200,000 | 4,820,586 | 4.1 % |

Sources: `splits`, `datazoo.full_split_sizes_kept_classes`, `datazoo.subsample_ratio_train_by_class_min_median_max`. The validation and test shares are 200,000 divided by the full size.
- Each split is a seeded uniform random subset of its dates (datazoo, `random_state` 420). The build is reproducible: `src/data.py` + `src/preprocess.py` rebuild `results/processed/` from `config.yaml`, and `tests/test_fit_on_train.py::test_datazoo_rebuild_is_identical` checks that the datazoo indices, labels and tensors are identical to the committed build.
- The three splits are disjoint in time (`test_split_dates_are_chronological_and_disjoint`). The effective train/val ratio is 71.4 / 28.6 (`splits.train_frac_of_train_val`).
- One class has no validation flow on the validation Sunday: `microsoft-notes` (`zero_support_classes.val`). No class is missing from the test sample (`zero_support_classes.test`).

### 3.3 Rare-class filter (< 500 flows)
- Rule: an app is kept only if it has at least 500 flows on **all train dates, Monday–Saturday, before subsampling** (`config.yaml` → `data.min_train_samples_per_app`; applied by datazoo).
- The counts are taken on 2021-10-04 … 2021-10-09 only (`datazoo.filter_counted_on_dates`). The validation Sunday is **not** counted (`datazoo.filter_counts_include_val_date` = false). Counting it as well would change **0 classes** (`datazoo.classes_changed_if_val_date_were_counted` = []).
- Removed (full train-date counts, `datazoo.removed_classes`): `adobe-search` 47, `apple-push` 375, `ctu-kosapi` 336, `eidentita` 289, `justice-isir` 49, `redmine` 65, `sumava-camdata` 58, `xiaomi-tracking` 42. The smallest kept class has 601 flows on the train dates (`cesnet-perun`, `datazoo.min_full_train_count_of_kept_classes`).
- Because the filter acts before subsampling, 48 classes have fewer than 500 flows in the 500,000-flow train sample, with a minimum of 56 (`splits.train_classes_below_500`, `splits.train_min_class_count`).
- Class count: 191 apps on the train dates (`datazoo.apps_on_train_dates`) − 8 removed (`datazoo.removed_classes`, length 8) = **183 classes** (`datazoo.known_classes_after_filter` = `splits.num_classes`).
- No other rows are removed: the chronological build has no cleaning step. The rare-class filter is the only filter, and the stored splits have exactly the datazoo subset sizes (`splits.train`, `splits.val`, `splits.test`).

### 3.4 Inputs
**Flow statistics (11 features, `artifacts/feature_order.json`), all `log1p`-transformed, then standardised:** `log_BYTES`, `log_BYTES_REV`, `log_PACKETS`, `log_PACKETS_REV`, `log_DURATION`, `log_PPI_LEN`, `log_PPI_DURATION`, `log_PPI_ROUNDTRIPS`, `log_bytes_per_pkt`, `log_bytes_per_pkt_rev`, `log_byte_ratio` (= log1p(BYTES_REV / (BYTES + 1))). `TCP_FLAGS` and `TCP_FLAGS_REV` were left out as a simplification; their effect was not measured.

**Per-packet information (PPI), `artifacts/ppi_config.json`:** three channels × 30 packets:
- `ipt`: inter-packet time, log1p of milliseconds;
- `direction`: +1 client→server, −1 server→client, 0 padding;
- `size`: payload bytes / 1500.

Flows shorter than 30 packets are zero-padded.
- **Why length 30:** the dataset delivers PPI for at most the first 30 packets carrying payload. 30 is therefore the longest sequence available, and the model can classify a flow early, without waiting for it to end. Shorter sequences were not evaluated.
- Checked on all stored flows (`results/demo_ppi_facts.json`):
  - every stored IPT is a whole number of milliseconds (`*.ipt_equals_float32_log1p_integer_share` = 1.0 in train, val and test);
  - `PPI_ROUNDTRIPS` equals the number of +1 packets directly followed by a −1 packet in 100 % of flows (`*.roundtrip_rule_match_share` = 1.0).

### 3.5 Preprocessing parity and frozen artifacts
- `scripts/check_preprocessing_parity.py` → `results/preprocessing_parity.json`. On all 200,000 test flows (`n_rows`), the raw datazoo flows rebuilt with `src/preprocess.py` give a max abs difference of **0.0** against the stored PPI tensors (each channel, `ppi_parity.max_abs_diff_per_channel`). The same holds for the stored flow vectors (`flow_parity.max_abs_diff_vs_stored_X_flow`), and the labels are identical (`labels_identical`).
- `artifacts/` holds `label_map.json`, `scaler.joblib`, `feature_order.json`, `ppi_config.json` and `sni_domains.json`. Their SHA-256 hashes, together with those of `models/cnn.pt`, `models/mlp.pt` and `models/rf.joblib`, are in `models/manifest.json` (`artifact_sha256_hashes`).

---

## 4. Models and Training

### 4.1 Models
| Model | Input | Size | Selection / stopping |
|---|---|---|---|
| Random Forest (`src/train_rf.py`) | 11 flow statistics | 100 trees, `max_depth` 30, `min_samples_leaf` 1 (`results/rf_train_eval.json` → `params`) | grid `max_depth` {20, 30} × `min_samples_leaf` {1, 5} (`config.yaml` → `rf`), best validation macro-F1 |
| MLP, no dropout (`src/update_mlp_final.py`, `FlowMLPFinal`) | 11 standardised flow statistics | 60,343 parameters, 11→256→128→183 with BatchNorm (`params.mlp_final_no_dropout_FlowMLPFinal`) | ≤ 50 epochs, early stop after 5 epochs without val macro-F1 improvement |
| 1D-CNN (`src/train_nn.py`, `PacketCNN1D`) | PPI tensor (3, 30) | 115,383 parameters (`params.cnn_PacketCNN1D`) | ≤ 50 epochs, early stop after 5 epochs without val macro-F1 improvement |

- **Weights evaluated:** both neural models are evaluated with the weights of their best validation epoch. The CNN keeps a deep copy of the best `state_dict` (`cnn_metrics_json.seed*.evaluated_weights`); the MLP reloads its best checkpoint from disk.
- **Why the MLP has no dropout:** it was chosen in a sanity check on the *archived* random-split run (`results/archive_random_val/mlp_sanity.csv`, seed 42). Removing dropout raised val macro-F1 from 0.3886 to 0.4551. That check was not repeated on the chronological split.

### 4.2 Class weighting (from the training code)
- **RF:** `class_weight='balanced_subsample'`.
- **MLP:** `CrossEntropyLoss` with sklearn `compute_class_weight('balanced')`, i.e. $w_c = N / (K \cdot n_c)$ on train labels.
- **CNN:** `CrossEntropyLoss` with the weights from `results/processed/meta.json`, $1/\sqrt{n_c}$ normalised to mean 1, range 0.216–3.838 (`class_weights_meta`).

### 4.3 MLP and CNN differ in input *and* in training settings (professor's feedback)
The MLP sees 11 whole-flow statistics; the CNN sees the 3 × 30 PPI sequence. They also differ in how they are trained. The stopping rule is the same for both, read from `config.yaml` (≤ `nn.epochs` = 50 epochs, patience `nn.patience_es` = 5, strict improvement of validation macro-F1). The remaining differences, from `docs/training_commands.md` ("Known differences"), are:

| Item | MLP (`src/update_mlp_final.py`) | CNN (`src/train_nn.py`) |
|---|---|---|
| Batch size | 256 train, 512 val/test (hardcoded) | `nn.batch_size` = 512 for train/val/test |
| Optimizer / weight decay | AdamW, lr 0.001, wd 1e-4 (decoupled), hardcoded | Adam, `nn.lr` 0.001, `nn.weight_decay` 1e-4 (L2 in the gradient) |
| LR scheduler | none | ReduceLROnPlateau, mode max, factor 0.5, patience `nn.patience_lr` = 2 |
| Loss weighting | sklearn `balanced` = N/(K·n_c) | `meta.json` `class_weights` = 1/sqrt(n_c), mean 1 |
| Best weights | best-validation `state_dict` saved to disk, reloaded before evaluation | deep copy in memory, restored before evaluation |

The CNN−MLP difference (test macro-F1 0.8565 versus 0.4470) therefore mixes the input representation, the architecture, the optimizer, the learning-rate schedule, the batch size and the class weighting. **It cannot be credited to the architecture.** The same holds for CNN versus RF (+16.56 pp, `metrics.cnn_minus_rf_test_macro_f1_pp`), where input and model family both differ. Only MLP versus RF uses the same input.

### 4.4 Preprocessing fitted on train only (professor's feedback)
| Fitted quantity | Fitted on | Checked by (`tests/test_fit_on_train.py`, 6/6 passed) |
|---|---|---|
| StandardScaler (11 flow features) | train split only (`src/preprocess.py`) | `test_scaler_fitted_on_train_only` |
| Rare-class filter | Mon–Sat train dates only, before subsampling (Section 3.3) | `test_class_filter_uses_full_train_dates` |
| CNN class weights | train counts after subsampling | `test_class_weights_from_train_counts_only` |
| Label encoder | train apps only (datazoo) | `test_datazoo_rebuild_is_identical` (class names identical) |
| Split dates and sizes | `config.yaml` | `test_split_dates_are_chronological_and_disjoint`, `test_sizes_match_config` |

The MLP's sklearn class weights are computed from `y_train` in `src/update_mlp_final.py`.

### 4.5 Hardware
- **Training:** the MLP and CNN were trained on the Apple M2 GPU via PyTorch MPS (`cnn_metrics_json.seed*.device` = `mps`; `results/predictions/mlp_seed*_metrics.json` → `device` = `mps`). The RF was trained on the CPU with `n_jobs` 4.
- **Machine:** Apple M2, 16 GB RAM (`environment.cpu`, `environment.ram_gb`). All inference times are measured on the CPU (Section 5.4).

---

## 5. Results

### 5.1 Main results (chronological split)

| Model | n | Train macro-F1 | Val macro-F1 (Sun 2021-10-10) | Test macro-F1 (`W-2021-41`) | Test accuracy | Val → test | Epochs run / best epoch | Train time |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 1 | 0.9996 | 0.7131 | 0.6909 | 0.7467 | −2.23 pp (−3.13 %) | – | 114.1 s |
| MLP, no dropout | 5 | 0.4788 ± 0.0031 | 0.4726 ± 0.0028 | 0.4470 ± 0.0035 | 0.5236 ± 0.0032 | −2.55 pp (−5.40 %) | 29/34/32/35/29 ; 24/29/27/30/24 | 332 ± 21 s |
| **1D-CNN** | 3 | 0.9175 ± 0.0033 | 0.8726 ± 0.0030 | **0.8565 ± 0.0050** | **0.8915 ± 0.0025** | −1.61 pp (−1.84 %) | 50/50/50 ; 50/49/48 | 1,079 ± 37 s |

Sources:
- `metrics.{rf,mlp,cnn}.{val_macro_f1, test_macro_f1, test_accuracy, val_to_test_drop_pp, val_to_test_drop_rel_pct}`;
- train macro-F1: `results/rf_train_eval.json` → `train_macro_f1`, `mlp_train_macro_f1`, `cnn_train_macro_f1`;
- epochs: `training_logs.{mlp_final,cnn}_seed*_log.csv.{epochs_run, best_val_epoch}`;
- train time: `metrics.rf.config_from_rf_metrics_json.train_time_sec` and `metrics.{mlp,cnn}.train_time_sec`.

Notes on the table:
- Train macro-F1 is computed on all 500,000 train flows with the evaluated weights.
- The RF model in `models/rf.joblib` is a re-fit that reproduces the grid-search run's predictions exactly (`results/rf_train_eval.json` → `reproduces_saved_test_preds_fraction` = 1.0).
- Test weighted-F1: RF 0.7444, MLP 0.5397 ± 0.0044, CNN 0.8925 ± 0.0024 (`metrics.*.test_weighted_f1`).
- Training hardware: Apple M2 GPU (MPS) for MLP and CNN, CPU for RF (Section 4.5).

### 5.2 Comparison with the archived random-validation run (labelled)

| Model | Archived run (validation = random split of `W-2021-40`): val / test / acc / val → test | This run (validation = Sun 2021-10-10): val / test / acc / val → test |
|---|---|---|
| RF (n = 1) | 0.7223 / 0.6908 / 0.7472 / −3.15 pp | 0.7131 / 0.6909 / 0.7467 / −2.23 pp |
| MLP (n = 5) | 0.4591 ± 0.0022 / 0.4412 ± 0.0018 / 0.5194 ± 0.0022 / −1.79 pp | 0.4726 ± 0.0028 / 0.4470 ± 0.0035 / 0.5236 ± 0.0032 / −2.55 pp |
| CNN (n = 3) | 0.8764 ± 0.0016 / 0.8485 ± 0.0028 / 0.8900 ± 0.0014 / −2.78 pp | 0.8726 ± 0.0030 / 0.8565 ± 0.0050 / 0.8915 ± 0.0025 / −1.61 pp |

Archived values: `results/archive_random_val/verified_numbers.json` → `metrics.*`.

**The differences between the two runs mix several changes:**
- the validation split (random versus chronological);
- a new 500,000 / 200,000 / 200,000 sample;
- the best-weights fix: the archived CNN was evaluated with last-epoch weights;
- the MLP stopping rule: archived ≤ 30 epochs with patience 3, now ≤ 50 with patience 5.

They cannot be attributed to any single one of these changes.

### 5.3 Chronological validation (professor's feedback)
- **Validation now lies between train and test in time:** it is the day after the last training day and the day before the test week. It therefore contains no flows from the training days, unlike the archived random split of the training week.
- **The gaps:**
  - The validation → test gap shrinks for the RF (3.15 → 2.23 pp) and the CNN (2.78 → 1.61 pp).
  - It grows for the MLP (1.79 → 2.55 pp), whose validation and test scores are both low.
- **What this shows:** for RF and CNN, the smaller gaps are *consistent with* the chronological validation day being a better estimate of performance on the following week than a random split of the training week. This is a single run on one week pair and the changes in Section 5.2 are mixed, so it is not a measured effect of the split alone.

### 5.4 Inference time (CPU, one protocol for all models)
Protocol, recorded in `inference_cpu_1k.protocol`:
- CPU only, 4 threads (`torch.set_num_threads(4)`, RF `n_jobs` 4);
- one call on the first 1,000 test flows, with 1 warm-up call followed by 20 timed calls (`time.perf_counter`);
- median and interquartile range (25th–75th percentile) reported.

Hardware and software: Apple M2, macOS, torch 2.2.1, scikit-learn 1.4.1.post1, numpy 1.26.4 (`inference_cpu_1k.hardware`, `inference_cpu_1k.versions`).

| Model (file) | Median ms / 1,000 flows | IQR (ms) |
|---|---|---|
| RF (`models/rf.joblib`) | 30.27 | 27.39–31.12 |
| MLP (`models/mlp.pt`, seed 1) | 0.63 | 0.59–0.67 |
| 1D-CNN (`models/cnn.pt`, seed 1) | 197.95 | 196.42–198.45 |

Source: `inference_cpu_1k.{rf,mlp,cnn}.{median_ms, iqr_ms}`. The timings vary between sessions, so only the ordering is robust: the MLP is fastest, then the RF, then the CNN.

---

## 6. Error Analysis (1D-CNN)

### 6.1 Per-class recall
Per-class metrics for all 183 services (CNN seed 1, test week) are in `results/per_class_cnn.csv`; the CSV is regenerated by `verify_report_numbers.py`. The median per-class recall is 0.9064. Ten classes have recall below 0.70, and one of them is below 0.50. Weakest recall:

| Service | Category | Test support | Train support | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| `uzis-plf` | Information systems | 31 | 76 | 0.4194 | 0.4483 | 0.4333 |
| `npm-registry` | Streaming media | 185 | 415 | 0.5946 | 0.8397 | 0.6962 |
| `booking-com` | Information systems | 234 | 299 | 0.5983 | 0.7368 | 0.6604 |
| `unpkg` | Streaming media | 299 | 708 | 0.6321 | 0.6429 | 0.6374 |
| `amazon-prime` | Streaming media | 190 | 257 | 0.6368 | 0.6836 | 0.6594 |
| `discord` | Instant messaging | 988 | 2,368 | 0.6498 | 0.8795 | 0.7474 |
| `google-drive` | File sharing | 481 | 817 | 0.6528 | 0.7153 | 0.6826 |
| `3dsecure` | Other services and APIs | 85 | 379 | 0.6588 | 0.4341 | 0.5234 |
| `netflix` | Streaming media | 129 | 656 | 0.6899 | 0.4472 | 0.5427 |
| `steam` | Games | 561 | 1,509 | 0.6970 | 0.6945 | 0.6957 |

Source: `results/per_class_cnn.csv`, columns `recall`, `test_support`, `train_support`, `precision`, `f1_score`. Categories are the dataset's categories as delivered (e.g. `npm-registry` is listed under *Streaming media*).

**Classes with zero support:**
- test: none (`zero_support_classes.test` = []);
- validation: `microsoft-notes` (`zero_support_classes.val`). Its validation F1 is undefined and enters validation macro-F1 only if the class is predicted.

### 6.2 Most confused pairs
Top-5 (true → predicted) pairs, CNN seed 1, test week (`top5_confused_cnn_seed1`, also `results/tables/top5_confused_cnn.csv`):

| True service | Predicted service | Count seed 1 | % of true class (test support) | Count seed 2 / seed 3 | Provider (data) |
|---|---|---|---|---|---|
| `office-365` | `outlook` | 305 | 4.2 % (7,182) | 296 / 258 | microsoft / microsoft |
| `instagram` | `facebook-media` | 256 | 9.2 % (2,776) | 277 / 269 | facebook / facebook |
| `google-ads` | `google-fonts` | 253 | 4.5 % (5,634) | 223 / 202 | google / google |
| `google-ads` | `youtube` | 223 | 4.0 % (5,634) | 242 / 213 | google / google |
| `google-ads` | `google-www` | 217 | 3.9 % (5,634) | 328 / 209 | google / google |

**What the data shows:** all five pairs share a provider (`servicemap.csv`), and `google-ads` is the true class in three of them.

**Hypothesis (not tested):** services of the same provider may be served by shared CDN or back-end infrastructure and produce similar size / direction / timing patterns in the first 30 packets. The model sees only the PPI sequence, not IP addresses, domains or TLS handshake fields.

---

## 7. Drift Across the Test Week and Protocol Scope (professor's feedback)

### 7.1 Per-day evaluation (`scripts/eval_cnn_per_day.py`)
Each day of `W-2021-41` was evaluated separately with the three CNN seeds. Each day has its own seeded sample of 200,000 flows (`cnn_per_day.days.*`, recomputed from `results/cnn_per_day_test.json` and `results/predictions/cnn_per_day_preds.npz`).

| Day | Classes present | Macro-F1 | Accuracy | Macro-F1, 173 classes present every day | Absent classes predicted (seed 1/2/3) |
|---|---|---|---|---|---|
| Mon 2021-10-11 | 183 | 0.8678 ± 0.0033 | 0.9003 ± 0.0017 | 0.8655 ± 0.0032 | 0 / 0 / 0 |
| Tue 2021-10-12 | 183 | 0.8577 ± 0.0038 | 0.8929 ± 0.0022 | 0.8569 ± 0.0034 | 0 / 0 / 0 |
| Wed 2021-10-13 | 176 | 0.8044 ± 0.0058 | 0.8822 ± 0.0030 | 0.8379 ± 0.0037 | 6 / 7 / 7 |
| Thu 2021-10-14 | 182 | 0.8439 ± 0.0030 | 0.8853 ± 0.0023 | 0.8457 ± 0.0030 | 1 / 1 / 1 |
| Fri 2021-10-15 | 182 | 0.8385 ± 0.0037 | 0.8891 ± 0.0024 | 0.8406 ± 0.0036 | 1 / 1 / 1 |
| Sat 2021-10-16 | 176 | 0.7990 ± 0.0108 | 0.9085 ± 0.0023 | 0.8355 ± 0.0065 | 5 / 6 / 7 |
| Sun 2021-10-17 | 175 | 0.7900 ± 0.0066 | 0.9013 ± 0.0025 | 0.8291 ± 0.0056 | 7 / 8 / 8 |

Keys: `classes_present`, `macro_f1`, `accuracy`, `macro_f1_common_classes`, `absent_classes_predicted_per_seed`, `cnn_per_day.n_classes_present_all_days` = 173.

- **Why Wed/Sat/Sun look worse:** on those days 7–8 classes have no flows, but the model still predicts some of them. sklearn's macro-F1 averages over every label that appears in the true *or* predicted labels, so each absent-but-predicted class adds an F1 of 0. On the 173 classes present every day, the Wed/Sat/Sun values are 0.8379, 0.8355 and 0.8291 instead of 0.8044, 0.7990 and 0.7900.
- **Trend on the common classes:** common-class macro-F1 falls from Monday (0.8655) to Sunday (0.8291), while accuracy does not (0.9003 on Monday, 0.9013 on Sunday). Frequent classes therefore hold up, and the decline is in the per-class average. This is consistent with a gradual shift away from the training week, and also with weekday/weekend differences in traffic mix. One week cannot separate the two, so no drift claim is made.
- **The per-day samples are not the weekly test sample:** they are drawn independently of the 200,000-flow weekly test sample and may overlap with it. Their scores are **not** averaged into a test number.

### 7.2 Protocol scope: QUIC, ECH, SNI
- **QUIC:** CESNET-TLS22 contains TLS over **TCP** only. QUIC (HTTP/3 over UDP) traffic is **out of scope**: these models were neither trained nor evaluated on it. Services that a browser reaches over QUIC are invisible to them.
- **ECH (Encrypted Client Hello):** the dataset's service labels come from TLS SNI domain patterns (`servicemap.csv`, column `Domains`; see `artifacts/sni_domains.json`). With ECH the SNI is encrypted, so ground-truth labels of this kind could not be built for such traffic. The models themselves do not use the SNI.
- **SNI noise:** labels assigned from SNI patterns can be wrong when a domain is shared by several services or is a generic CDN name. Such label noise was not measured here.

---

## 8. Figures

All figures are in `results/figures/` and were generated by `scripts/regenerate_outputs.py` or `src/preprocess.py` from this run's files.

![Validation vs. test macro-F1](../results/figures/val_vs_test_drop.png)
![Per-class F1 comparison](../results/figures/per_class_f1_comparison.png)
![Confusion matrix, 20 services with most misclassified test flows (CNN seed 1)](../results/figures/confusion_matrix_top20.png)
![Training-set class distribution](../results/figures/eda_class_distribution.png)
![PPI sequence lengths (train)](../results/figures/eda_ppi_lengths.png)
![Flow feature histograms (train)](../results/figures/eda_feature_histograms.png)
![Random Forest feature importances](../results/figures/rf_feature_importances.png)

Appendix: full 183 × 183 row-normalised confusion matrix, `results/figures/confusion_matrix_best_model.png`. Per-epoch training logs are in `results/logs/` (`cnn_seed*_log.csv`, `mlp_final_seed*_log.csv`).

---

## 9. Summary

1. **CNN on PPI:** test macro-F1 0.8565 ± 0.0050, versus RF 0.6909 and MLP 0.4470 ± 0.0035 on flow statistics. Input and training settings differ, so this is not an architecture comparison (Section 4.3).
2. **MLP versus RF on the same 11 features:** the RF is far ahead on test macro-F1 (0.6909 versus 0.4470). The RF nearly memorises the training set (train 0.9996), while the MLP under-fits (train 0.4788 ≈ val 0.4726).
3. **Chronological validation:** the val → test gaps are 2.23 pp (RF), 2.55 pp (MLP) and 1.61 pp (CNN) (Section 5.3).
4. **Latency (CPU, median per 1,000 flows):** MLP 0.63 ms, RF 30.27 ms, CNN 197.95 ms.

---

## 10. Limitations

- **CNN hit the 50-epoch cap.** The best epochs are 50, 49 and 48 of 50 (`cnn_metrics_json.seed*.best_val_epoch`), and early stopping never triggered. Validation macro-F1 was still rising for seeds 1 and 2 (seed 1: 0.8724 at epoch 49, 0.8739 at epoch 50; seed 2: 0.8721 at epoch 48, 0.8747 at epoch 49; `results/logs/cnn_seed{1,2}_log.csv`). The reported CNN score is therefore a lower bound for seeds 1-2 (still rising at the cap); seed 3 peaked at epoch 48.
- **RF at the edge of its grid and over-fitting.** The best `max_depth` (30) is the largest value in the grid {20, 30}, and the trees reach that depth (`metrics.rf.config_from_rf_metrics_json.avg_tree_depth` = 30.0). Train macro-F1 is 0.9996 versus 0.7131 on validation. Deeper or more regularised forests were not tried.
- **MLP high bias.** Train macro-F1 (0.4788 ± 0.0031) is close to validation (0.4726 ± 0.0028), i.e. the model under-fits. The cause (capacity, the 11 features, or the optimisation settings in Section 4.3) was not tested.
- **CNN CPU reload parity is 0.999995, not 1.0.** Reloaded on the CPU, `models/cnn.pt` reproduces 199,999 of the 200,000 saved test predictions (`results/preprocessing_parity.json` → `model_parity.cnn_pred_agreement`; differing row 170203). That flow is an exact tie between two classes; the model was trained on MPS. The MLP reproduces 1.0.
- **Per-day samples** are independent of the weekly test sample (Section 7.1).
- **One test week and one week pair.** Train, validation and test come from two consecutive weeks of October 2021. No longer-term evaluation was done.
- **Closed set.** Every test flow belongs to one of the 183 training services. Unknown services and a reject option, as studied in the dataset paper, are not handled.
- **Scope:** TLS over TCP only, labels derived from SNI, no QUIC (Section 7.2). `TCP_FLAGS` were excluded.
