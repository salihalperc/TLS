# Project status (2026-11-07)

## Source of truth (cite these, nothing else)
- `results/verified_numbers.json` ← `scripts/verify_report_numbers.py --with-datazoo`: splits, class counts/weights, all CNN/MLP metrics (mean ± sample std, n seeds), epochs/times, params, MLP+CNN train F1, latency (key `inference_cpu_1k`), confused pairs, datazoo facts.
- `results/rf_train_eval.json` ← `scripts/rf_train_eval.py`: RF train F1, RF latency, re-fit agreement; also writes `models/rf.joblib`, `results/predictions/rf_refit_preds.npz`.
- `results/preprocessing_parity.json` ← `scripts/check_preprocessing_parity.py`: raw→tensor parity, recovered scaler.
- `results/demo_ppi_facts.json` ← `scripts/check_demo_ppi_facts.py`: max in-PPI gap, IPT resolution, PPI_ROUNDTRIPS rule (all stored splits).
- `artifacts/` (label_map, scaler, ppi_config, feature_order) and `models/manifest.json` (metrics + SHA-256 of artifacts/models).
- Derived (regenerate, don't edit by hand): `results/run_details.json`, `results/tables/*`, figures ← `scripts/regenerate_outputs.py`; manifest ← `scripts/update_manifest.py`.
- Check everything: `venv/bin/python tests/test_artifacts.py` (8 tests; ~70 s, RF load dominates).
- Demo tests: `for t in demo/tests/test_*.py; do venv/bin/python $t; done` (14 files since demo-present; no pytest in venv; SKIP is reported, never counted as pass). Demo deps: `requirements-demo.txt`; capture needs Wireshark (dumpcap, tshark).

## Verified
- Target service (APP), 183 classes = 186 datazoo known apps minus 3 removed by <500 rule on full train counts (apple-push, ctu-kosapi, eidentita).
- Splits 500k/200k/200k (train/val 71.4/28.6, not 80/20). Val = datazoo split-from-train, random_state 420. Subsampling code missing; datazoo size options do not reproduce it.
- Seeds: CNN n=3, MLP n=5, RF n=1. CNN test macro-F1 0.8485 ± 0.0028.
- CNN uses weighted CE (1/sqrt(n_c), mean 1); MLP sklearn 'balanced'; RF balanced_subsample.
- Labels mapped to real names via datazoo encoder + servicemap.csv (count correlation r = 1.00000).
- CNN seed-1 retrain reproduces logged run exactly (100 % test preds); train F1 0.9131. (ARCHIVED random-split run only; not re-checked for chrono-val.)
- Row-level parity on 26,045 matched raw test flows: build_cnn_tensor max abs diff 0.0, CNN preds 100 %; flow vectors 4.8e-7 with recovered scaler, MLP 100 % (500 flows).
- PPI_ROUNDTRIPS = number of +1 packets directly followed by a -1 packet: matches 100 % of stored train (500k), val (200k), test (200k) flows (scaler inverted; results/demo_ppi_facts.json). PPI_LEN = payload packets in PPI, 100 %.
- Stored IPTs are whole ms: 100 % of real-packet ipt values equal float32(log1p(integer)) in all splits; first ipt always 0. Non-first exact-zero share 48.4 % (train) / 49.0 % (test).
- Max in-PPI gap: train 284,793 ms, val 256,204 ms, test 198,195 ms. A 30 s idle timeout would split 1,960 train / 978 test flows → demo idle timeout set to 285 s.

## Fixed
- label_map.json (was Service_<code>); now written by src/preprocess.py (results/processed/label_map.json, copied to artifacts/).
- scaler.joblib was identity (mean 0, scale 1) → exact original scaler recovered.
- preprocess.py log_byte_ratio = log1p(BYTES_REV/(BYTES+1)) (was inverse).
- models/cnn.pt, mlp.pt held configs only → now config + state_dict; models/rf.joblib saved (1.17 GB, keep out of git).
- train_nn.py: --tag, --save-model, train F1. Known bug documented, NOT fixed: "best" weights are a shallow copy → last-epoch weights evaluated.
- Report rewritten from verified files; datazoo pinned ==0.2.0; tests now reload models and compare predictions.
- Deleted fabricating scripts: audit_and_rebuild.py, collect_run_details.py, update_report.py.

## Open items
- MLP epochs/train time not logged (TBD); cleaning row counts TBD. PPI_ROUNDTRIPS rule now verified on stored
  data (see Verified), but docs/ppi_definition.md still carries the old hardcoded 100 % values from scripts/verify_ppi.py.
- RF re-fit agrees 99.54 % with original run (not bit-identical); report keeps original RF numbers.
- 8.7 % of matched flows differ in BYTES/PACKETS/DURATION only (cause unverified).
- IPT quantisation rule (floor / round / difference of ms-truncated timestamps) cannot be determined from integer data; demo uses `ipt_rounding: floor` provisionally (demo/config.yaml). Sources: ipfixprobe PSTATS stores `struct timeval` (us) per packet and exports raw timestamps (src/plugins/process/pstats/src/pstats.hpp, commit 1a80553); datazoo reads PPI already as ms IPT; the conversion step is not published. Decided on own traffic in M3 (task in demo_design.md §15). Closed (Dec 18): floor kept, see "M3 live validation" below.
- Demo BYTES/PACKETS = IP length / count over all packets per direction: definition unverified (RF input only).
- zotero has 0 test flows; CNN seed 3 wall-clock anomaly (28,806 s); RF overfits (train 0.9995 vs val 0.7223).
- Demo: docs/demo_design.md exists. M0 done; M1 done (demo/flows.py, features.py, sources.py DatasetSource, config.yaml, 3 test files, 23 tests pass). Quiet trigger added (5 s, provisional predictions). M2 done (inference.py, pipeline.py, server.py, web UI in DATASET mode; 7 test files, 36 tests pass). Run: `venv/bin/python -m demo.server` → http://127.0.0.1:8000. Live running accuracy in the UI is a demo counter, not a report number. M3 done (Nov 11): demo/capture.py (dumpcap → metadata JSON lines), pcapio.py, tls_sni.py, sni_map.py (+ artifacts/sni_domains.json ← scripts/build_sni_map.py), LiveSource, `--mode live`, demo/run_demo.sh (permission check + exact fix; `--sudo-capture`), eval_pcap.py; 10 test files, 55 pass, 2 skipped (own-traffic fixture `demo/tests/fixtures/live_parity.pcap` not recorded yet). Live parity vs tshark proven on a synthetic pcap only; own-traffic parity, rehearsal pcap and the ipt_rounding choice are open. M4 next, after review. (Update Dec 18: these three M3 items are closed, see "M3 live validation" below.) M4 done with reduced scope (Dec 18, branch demo-m4, see "Demo M4" below). M5 done (Dec 22, branch demo-m5, see "Demo M5" below).

## Chronological validation rebuild (Nov 11, branch chrono-val) - STEP 9 DONE (Dec 11)
- Professor feedback: validation must be chronological. config.yaml `data`: train = W-2021-40 Mon-Sat (20211004-09),
  val = Sun 20211010 (datazoo VALIDATION_DATES), test = W-2021-41; seeded uniform subsets 500k/200k/200k, random_state 420;
  apps with < 500 flows on all train dates removed (datazoo, before subsampling).
- Old random-split results -> results/archive_random_val/ (README there). Old processed npz stay in commit 53e2bb7.
- src/data.py + src/preprocess.py rebuild results/processed/ (X_ppi, X_flow_raw, X_flow, y, meta.json, scaler.joblib,
  label_map.json) in < 1 min; tests/test_fit_on_train.py 6/6 (scaler/class weights from train only, chronology,
  sizes, datazoo rebuild identical; indices also identical with the datazoo cache bypassed).
- Training code fixed before retraining: train_nn.py best-weights deep copy; update_mlp_final.py measures train time
  (the archived 12.5 s was typed), saves val preds and epoch logs, no longer edits the manifest; train_rf.py label-only preds.
- New: scripts/eval_cnn_per_day.py, scripts/check_training_outputs.py, docs/training_commands.md (the user runs step 5).
- Before step 5: MLP stopping rule aligned with CNN (epochs, patience_es, strict improvement), from config.yaml.
  Remaining MLP/CNN training differences listed in docs/training_commands.md; report them in step 6.
  docs/project_report.md:83 is stale (≤ 30 epochs, patience 3); fix with the report (step 6 did not edit the report).
- Until step 6, artifacts/ and models/ are still the archived set (old class index order), so tests that combine them
  with the new processed data or with archived files fail; this is expected and resolved in steps 7-8.

### Step 5 (Dec 10-11) and step 6 (Dec 11)
- Step 5 run by the user at code commit 25b1b0d (`results/logs/stdout/commit.txt`); `check_training_outputs.py` passed
  for rf, mlp, cnn, perday. Outputs committed in 1aa4737 (models/rf.joblib stays ignored). `results/logs/` is
  NOT committed yet: scanned, no local paths / user names / hostnames (only relative paths, commit hash, device mps).
- `scripts/verify_report_numbers.py` adapted to this run (class names from results/processed/label_map.json; logs = *.csv
  only; CNN train F1 from cnn_seed*_metrics.json; MLP latency on seed 1 by name (before: last loop variable = seed 5);
  CNN latency SKIPPED while models/cnn.pt is the archived model; datazoo section rewritten (old helper no longer
  exists); new keys `cnn_per_day`, `label_order_vs_artifacts`, `metrics.*.train_time_sec`). Nothing from
  results/archive_random_val/ is read. Also writes results/per_class_cnn.csv, results/tables/top5_confused_cnn.csv.
- Key results (all `results/verified_numbers.json` unless noted; mean ± sample std):
  - CNN n=3: val `metrics.cnn.val_macro_f1` 0.8726 ± 0.0030, test `metrics.cnn.test_macro_f1` 0.8565 ± 0.0050,
    acc 0.8915 ± 0.0025, train `cnn_train_macro_f1` 0.9175 ± 0.0033, time `metrics.cnn.train_time_sec` 1,079 ± 37 s.
  - MLP n=5: val 0.4726 ± 0.0028, test 0.4470 ± 0.0035, acc 0.5236 ± 0.0032, train `mlp_train_macro_f1`
    0.4788 ± 0.0031, time 332 ± 21 s; epochs run 29/34/32/35/29, best 24/29/27/30/24 (`training_logs`).
  - RF n=1: val 0.7131, test 0.6909, acc 0.7467 (`metrics.rf`); train 0.9996 and latency 30.96 ms/1k
    (`results/rf_train_eval.json` `train_macro_f1`, `inference_cpu_1k_ms.mean_ms`); re-fit reproduces saved preds 1.0.
  - Report uses rf_train_eval.json latency only (warm-up + mean of 3, perf_counter). train_rf.py's 258.1 ms/1k
    (`rf_metrics.json` `inference_time_1k_sec`) is one cold call (time.time, no warm-up) right after fit.
  - Per-day (`cnn_per_day`): macro-F1 0.79-0.87; Wed/Sat/Sun lower mainly because 7-8 absent classes are still
    predicted (F1 0 in sklearn macro); on the 173 classes present all 7 days 0.83-0.87. Do not average into a test number.
- MLP std printed by update_mlp_final.py was ddof=0 (0.0031); the report uses ddof=1 (0.0035). Fixed in step 7.

### Step 7 (Dec 11): artifacts, models, manifest, outputs
- Sample std (ddof=1) everywhere a mean ± std over seeds is printed/stored; hardcoded fallback values removed.
  Turkish prints/comments translated in update_mlp_final.py, train_rf.py, config.yaml (text only).
- Three legacy src/ scripts (config-only model export, old label-map builder, old evaluation tables) were superseded
  by scripts/update_manifest.py and scripts/regenerate_outputs.py and deleted in step 8.
- artifacts/label_map.json, scaler.joblib := results/processed copies (SHA-256 02080f8f..., 1608b0b6...; was 0a6b6233...,
  3629d81b...). Scaler reproduces stored train X_flow exactly (max abs diff 0.0). feature_order.json / ppi_config.json
  unchanged: they describe build_flow_vector / build_cnn_tensor, which are identical to commit 53e2bb7 (AST check).
  New label_map has no app_code field (only read via .get fallbacks). `label_order_vs_artifacts.same_order`: true.
- models/cnn.pt := models/cnn_seed1.pt (pre-fixed demo choice); models/mlp.pt from MLP seed 1 (scripts/update_manifest.py,
  num_classes/in_features now read from meta.json; stale notes "99.54 %", "seed 1 retrain" replaced by values from files).
  CPU reload: MLP 1.0, CNN 0.999995 = 1 of 200,000 test flows (row 170203: top-2 softmax 0.2081475 vs 0.2081473, exact
  tie; trained on mps) -> results/preprocessing_parity.json `model_parity`. Exact CNN 1.0 claims no longer hold.
- artifacts/sni_domains.json rebuilt: byte-identical (keyed by name; 791/803 patterns map to training classes).
- scripts/check_preprocessing_parity.py rewritten for the reproducible build (datazoo test split = stored rows 1:1;
  no row matching, no scaler recovery, does NOT write artifacts/): all 200,000 test rows: PPI and flow vector max abs
  diff 0.0, labels identical. Fixture results/fixtures/parity_500.npz = seeded random 500 rows (random_state 420).
- results/demo_ppi_facts.json: max in-PPI gap 299,906 ms (train), 172,894 (val), 291,511 (test). demo/config.yaml
  idle_timeout_s 285 -> 300 (user decision; = CESNET 300 s active timeout). docs/demo_design.md §4/§15 still say
  30 s / 285 s -> fix in step 9.
- NEW demo finding: 780 train / 300 val / 272 test stored flows have a PPI span > 300 s (max 317-318 s), so the demo's
  active_timeout_s 300 splits them. Fixture row 450 (305.8 s) fails demo/tests/test_dataset_parity.py
  test_packet_path_reproduces_stored_tensor_all_ipt_modes (+ dependent CNN test). Not fixed (demo code / design
  decision for step 9): e.g. active timeout > 318 s in the assembler, or document the split.
- demo/server.py:68-69 reads verified_numbers key cnn_seed1_retrain_vs_logged (archived run) -> KeyError,
  demo/tests/test_server.py test_rest_and_websocket FAILS. Fix in step 9 (demo code).
- verify_report_numbers.py: CNN latency on models/cnn.pt 201.9 ms/1k, MLP 0.72 ms/1k (3 runs + 1 warm-up, 8 torch
  threads, `inference_cpu_1k`); RF 30.96 ms/1k (rf_train_eval.json, 3 runs, n_jobs 4). Latency varies run to run.
- regenerate_outputs.py adapted (CNN train F1 / train time from verified_numbers, labels from meta, run_details split
  description from config, no archived inputs); wrote run_details.json, tables/table2, table3, 5 figures.
- Tests (Dec 11): test_artifacts 8/8, test_fit_on_train 6/6, demo: capture 9/9, flows 17/17, inference 2/2,
  leakage 4/4, pipeline 3/3, sources 3/3, tls_sni 7/7, pcap_parity 1/3 + 2 SKIP (own-traffic pcap missing),
  dataset_parity 5/7 FAIL (active timeout, above), server 1/2 FAIL (KeyError, above).
- Stale claims: project_report.md:83/88/104 and README.md:74 fixed in step 8 (report rewritten); docs/demo_design.md:8
  (100 % CNN parity, archived model) left for step 9.

### Step 8 (Dec 11): report and README
- Deleted (nothing imported them): src/export_artifacts.py, src/build_label_map.py, src/evaluate.py. Remaining Turkish
  strings translated (src/preprocess.py, src/plots.py, src/error_analysis.py, scripts/verify_ppi.py,
  scripts/mlp_sanity_check.py); src/, scripts/, tests/, config.yaml now English only.
- Latency: one protocol in scripts/verify_report_numbers.py (`inference_cpu_1k`): CPU, 4 threads (torch + RF n_jobs),
  1 warm-up + 20 timed calls on the first 1,000 test flows, median + IQR, CPU model and versions recorded. Last run:
  RF 30.27 ms (IQR 27.39-31.12), MLP 0.63 (0.59-0.67), CNN 197.95 (196.42-198.45). Values change slightly per run:
  after any re-run of verify_report_numbers.py, re-run regenerate_outputs.py and update the report's Section 5.4/9.
  rf_train_eval.json `inference_cpu_1k_ms` (mean of 3) and rf_metrics.json `inference_time_1k_sec` are no longer cited.
- verify_report_numbers.py also writes `categories` (21 categories from label_map) and `zero_support_classes`
  (val: microsoft-notes; test: none). regenerate_outputs.py table2 uses the new latency keys;
  update_readme_results.py names the train/val dates.
- docs/project_report.md rewritten from verified files (professor's feedback: 4.3 inputs + training settings,
  3.1/3.3 classes and filter, 5.3 chronological validation, 4.4 train-only preprocessing, 6 per-class recall +
  confusions, 7 per-day drift + QUIC/ECH/SNI scope; 5.1/5.2 main and archived tables; 10 limitations; 2 related work).
  Checked by a script that re-derives 142 formatted values from their files (all present); no "CATEGORY" target,
  "Packet Profile", "concept drift confirmed", "far superior", bare class codes.
- Archived CNN val->test gap is 2.78 pp (archive verified_numbers `metrics.cnn.val_to_test_drop_pp` = 2.7834), not 2.79.
  MLP gap grew (1.79 -> 2.55 pp); the report says so.
- README: results table regenerated (scripts/update_readme_results.py), split description, reproducibility, training
  times, commands, large files and limitations updated from files.
- (step 9: the "rows removed in cleaning" TBD was deleted; the chrono-val build has no cleaning step.)
- docs/ppi_definition.md (old hardcoded values from scripts/verify_ppi.py) is no longer cited by the report; the
  report cites results/demo_ppi_facts.json instead. scripts/verify_ppi.py and scripts/mlp_sanity_check.py are
  archived-run tools (not re-run).
- Tests unchanged vs step 7 (demo dataset_parity 5/7 and server 1/2 still FAIL, step 9).

### Step 9 (Dec 11): demo fixes and docs
- Timeouts from data: scripts/check_demo_ppi_facts.py adds `*.max_ppi_span_ms`, `*.flows_with_ppi_span_gt_300000ms`,
  `max_ppi_span_ms_all_splits` (318,282 ms, val) to results/demo_ppi_facts.json. demo/config.yaml: idle_timeout_s 300
  (= ceil(max_ipt_ms_all_splits)), active_timeout_s 300 -> 319 (= ceil(max_ppi_span_ms_all_splits)); wrong
  "300 s = CESNET active timeout" claim removed. Stored flows split: old active 300 s 780/300/272, new 319 s 0/0/0;
  idle 300 s 0/0/0. New test test_configured_active_timeout_splits_no_stored_flow.
- demo/server.py: /api/metrics reads verified_numbers (metrics, inference_cpu_1k.cnn.median_ms + protocol) and the demo
  model's tag from models/cnn.pt -> results/predictions/<tag>_metrics.json; no cnn_seed1_retrain_vs_logged.
  UI line shows train -> val -> test periods. Server run in DATASET mode: /api/status + /api/metrics OK.
- Tests: all pass (test_artifacts 8/8, test_fit_on_train 6/6, demo dataset_parity 8/8, server 2/2, others as step 7);
  2 SKIP in test_pcap_parity (own-traffic pcap is git-ignored, not recorded yet).
- Docs: demo_design.md §0/§2 P5/§4/§5/§10/§11/§12/§15; training_commands.md status; CLAUDE.md -> status.md +
  training_commands.md; ann_fix_prompts.md marked ARCHIVED. Report §3.3 class arithmetic, cleaning TBD deleted,
  CNN lower-bound sentence (report + README).
- Privacy check: no pcap, fixtures, demo/data, data/, rf.joblib, VALIDATION.md, demo_ipt_rounding.json tracked.
  Test IPs are synthetic: RFC 5737 documentation ranges, RFC 1918 private (10.x) and loopback; no captured addresses.
  Domains only synthetic test SNIs, references and the public servicemap (artifacts/sni_domains.json).
- results/processed/train_data.npz is 57.5 MB (tracked, GitHub warns > 50 MB); it can be rebuilt bit-identically from
  datazoo (tests/test_fit_on_train.py); untracking it is an open option. User decision (Dec 11): accepted as is
  (already on origin since b5e2778; data CC BY 4.0, attribution in NOTICE.md); no LFS, no history rewrite.
- Next after the merge: M3 manual live tests (own-traffic parity pcap, rehearsal pcap, ipt_rounding choice), M4, M5.

### Report revision (Dec 11, branch report-fixes, not merged)
- Figures: eda_ppi_lengths.png / eda_feature_histograms.png were written by src/preprocess.py in b5e2778, the same
  commit as results/processed/ (the chrono-val data build). Re-drawn from results/processed/train_data.npz with the
  same plot code and the default (MacOSX) backend they are byte-identical, so they were NOT regenerated. Under the Agg
  backend that scripts/regenerate_outputs.py forces, the bytes differ (rendering only), so they were not added there.
  Filesystem mtimes are checkout times (all 11:32) and say nothing.
- scripts/verify_report_numbers.py: new key `per_class_cnn_seed1` (median recall, n below 0.70 / 0.50, Spearman
  recall vs train support via scipy 1.17.1, train-support medians); new flag --reuse-latency; without
  --with-datazoo the stored `datazoo` block is kept; both listed in `reused_from_previous_run`. Run with
  --reuse-latency: verified_numbers.json changed only by the two added keys.
- docs/project_report.md: §1 motivation + RQ1-3 + contributions; conventions line; §3.4 log1p note; §4.4 label
  encoder row; §5.4 title + batch-size-1 note; §6.1 seed-1 statement + per_class_cnn_seed1 keys; §7.2 QUIC
  consequence; §8 figure provenance; new §9 Live Demo (Summary -> §10, Limitations -> §11); §10 items 3-6; §11 three
  limitations (seed wording: seeds also change mini-batch order via torch.manual_seed + shuffled DataLoader).
- Checks: banned phrases 0, figure paths exist, README table up to date, test_artifacts 8/8.
- Live accuracy in report §9: TBD (demo/VALIDATION.md, after the rehearsal).

### Open questions after step 6
1. Rare-class filter: counted on Mon-Sat only (`datazoo.filter_counted_on_dates`), val day not included; counting
   Sunday too would change 0 classes (`datazoo.classes_changed_if_val_date_were_counted`). Closed, no action.
2. MLP underfits: train 0.4788 vs val 0.4726 (0.6 pp gap), both far below CNN; early stopping triggered for all seeds.
   Final MLP = no dropout: `FlowMLPFinal` in src/update_mlp_final.py:30-44 has no Dropout layer (src/models.py FlowMLP
   has Dropout 0.3 and is not the final model). Turkish prints in update_mlp_final.py:81, :168 (not changed yet).
3. CNN best epoch 50/49/48 of 50 (`cnn_metrics_json`): early stopping never triggered; val F1 still rising under LR
   decay -> limitation (50-epoch cap), no retrain planned. Bit-exact retrain reproducibility was verified on the
   archived run only (this file "Verified" section, docs/project_report.md:88, :104); MPS retrain not re-checked.
4. RF best params at grid edge (max_depth 30 = largest in config.yaml rf.max_depth_grid; avg_tree_depth 30.0): limitation.
5. Label order: same 183 classes as artifacts/label_map.json but 181/183 indices differ
   (`label_order_vs_artifacts`) -> every artifact/fixture indexed by class must be regenerated together:
   artifacts/label_map.json + scaler.joblib (from results/processed), models/cnn.pt = copy of models/cnn_seed1.pt
   (fixed in advance, not chosen by test score), models/mlp.pt + models/manifest.json (scripts/update_manifest.py),
   artifacts/sni_domains.json (scripts/build_sni_map.py; keyed by name, regenerate for provenance),
   results/fixtures/parity_500.npz + results/preprocessing_parity.json (scripts/check_preprocessing_parity.py),
   results/demo_ppi_facts.json (scripts/check_demo_ppi_facts.py), demo fixtures, tests (tests/test_artifacts.py,
   demo/tests/*), README results table (scripts/update_readme_results.py), results/tables + figures
   (scripts/regenerate_outputs.py). Then re-run verify_report_numbers.py for CNN latency.
6. Commit results/logs/ (proposed: yes, no private data found) - awaiting the user's decision.

## MLP fairness ablation (Dec 15, branch mlp-ablation) - phase 1: code only, nothing trained
- Pre-registered (written before any result): "The main-table MLP stays the final MLP; the ablation is reported in a
  separate table whatever its result; seeds 1-5; no further tuning."
- Design: final MLP architecture (`FlowMLPFinal`, imported from src/update_mlp_final.py) trained by src/train_nn.py
  `--model mlp_final` with the CNN path's settings. MLP ablation vs CNN = input + architecture only; MLP final vs
  MLP ablation = training settings only (docs/training_commands.md "Known differences").
- Outputs (tag mlp_cnnsettings_seed{s}): results/predictions/*_preds.npz, *_metrics.json, results/logs/*_log.csv,
  models/checkpoints/*.pt; the script refuses to run if any target exists. Commands, runtime estimate and check:
  docs/training_commands.md §5; `scripts/check_training_outputs.py mlp_ablation`.
- CNN path unchanged: old (main d6e097f) vs new train_nn.py, CNN, seed 1, 1 epoch on 2,000 rows per split, CPU:
  identical predictions, metrics (except times), epoch log (except epoch_time), checkpoint config and weights.
  tests/test_artifacts.py 8/8 (it does not exercise train_nn.py; it checks the saved models).
- (Fixed in phase 2, see below.) Pre-existing: `check_training_outputs.py cnn mlp` failed 11 "written after the data build" checks on a
  fresh checkout (git sets mtimes at checkout; same on main). New ablation outputs will be newer than meta.json.
- Phase 2 (Dec 15): the user ran the 5 seeds at code commit 7960fa5 (`results/logs/stdout/mlp_ablation_commit.txt`);
  `check_training_outputs.py mlp_ablation` passed; outputs committed in 1fd7a1b (incl. checkpoints and stdout logs;
  stdout logs scanned: no local paths, user names or hostnames).
- `scripts/verify_report_numbers.py --reuse-latency`: new keys only (`metrics.mlp_cnnsettings`,
  `metrics.decomposition_test_macro_f1`, `training_logs.mlp_cnnsettings_seed*_log.csv`, note); no existing value changed.
  Results (mean ± sample std, n=5): test macro-F1 0.5383 ± 0.0048 (MLP final 0.4470), val 0.5621 ± 0.0052, train
  0.5844 ± 0.0055 (still high bias); epochs 50/50/44/49/50, seeds 1, 2, 5 at the 50-epoch cap.
  Decomposition (test means): CNN - MLP final 40.94 pp = 9.12 pp training settings (22.3 %) + 31.82 pp input +
  architecture (77.7 %); RF - MLP ablation 15.26 pp.
- Wall-clock stalls (`metrics.mlp_cnnsettings.stalls_flagged`, user-flagged): seed 3 epoch 4 466.2 s, seed 2 epochs
  44-46 15.8/26.0/36.6 s (medians 6.58 / 6.80 s); by rule > 2x seed median also seed 2 epoch 47 (20.4 s) and seed 3
  epoch 2 (21.1 s) (`epochs_over_2x_seed_median`). Cause unverified (sleep / App Nap likely; caffeinate -dims was
  used). Train time 448 ± 188 s wall-clock, 331 ± 32 s as median epoch x epochs.
- Report: new §5.5 (settings changed, pre-registration, 4-model table, decomposition, caveats), §4.3 numbers, abstract
  (1 sentence), conventions (ablation n=5), §1 RQ1 pointer + contribution, §10 item 3 (items 4-7 renumbered), §11
  (MLP high bias with CNN settings; settings not separated; stalls). Main table §5.1 unchanged.
- README: ablation in a separate labelled table below the main table (`update_readme_results.py`; `--check` OK).
- `check_training_outputs.py`: "written after the data build" no longer depends on mtimes: git commit order
  (output's last commit strict descendant of results/processed/meta.json's last commit) for clean tracked files; for
  untracked files listed in models/manifest.json (models/rf.joblib) SHA-256 vs the manifest, which itself passes the
  git check; mtime only as a last fallback (uncommitted new runs). Before: `all` 13 FAILs here, 33 in a fresh clone.
  After: `all` 278 OK / 0 FAIL here and in a fresh `git clone` (rf.joblib symlinked in, meta.json touched to be the
  newest file); `mlp_ablation` 115 OK in the clone; no check used the mtime fallback.
- Checks: report numbers re-derived from verified_numbers.json (all found, no conflicting roundings), banned phrases 0,
  8 figure paths exist, README `--check` OK, tests/test_artifacts.py 8/8. results/tables and figures were not
  regenerated (they do not show the ablation).

## M3 live validation (Dec 18, commit 05ffd5a) - CLOSED
- Rehearsal: demo/data/rehearsal.pcap (git-ignored), 2026-12-18 09:14-09:24 (597 s), en0, `tcp port 443`, QUIC
  disabled in Chrome (user-reported). 139,440 TCP packets, 520 5-tuples, 319 ClientHello (all with SNI), 29 with the
  ECH extension (SNIs are real host names: likely GREASE ECH). Details and all tables: demo/VALIDATION.md (git-ignored).
- Own-traffic parity: demo/tests/test_pcap_parity.py 3/3 (fixture: 67 streams, 1,136 packets); test_capture 9/9.
- ipt_rounding: floor kept (pre-set rule; modes differ by at most 1 top-1 / 2 top-3 flows; results/demo_ipt_rounding.json,
  git-ignored). Mode choice and live accuracy come from the same pcap.
- Live accuracy (floor, 170 flows with a reference label): top-1 20 (11.8 %), top-3 50 (29.4 %); tau split
  >= 0.5: n 75, 10 / 19; < 0.5: n 95, 10 / 31. Source: results/demo_live_diagnosis.json (git-ignored; keys
  accuracy, tau_split_and_grammarly, category_level). Domain-shift finding, not a report metric.
- Diagnosis (diagnostics, not evaluations): ClientHello-size counterfactual no gain; client SYN MSS 1460, server
  SYN-ACK MSS 1340-1420 (cause unverified); full-size remap {1392,1412,1420} -> 1448/1460: +5/+6 top-1; PPI definition
  differences small (4 retransmitted packets in 4 flows). Conclusion: shift not reducible to one factor.
- dumpcap `-P` (deprecated) -> `-F pcap` in demo/capture.py (+ assertion in demo/tests/test_capture.py, docstring in
  demo/pcapio.py); dumpcap 4.6.9 output on the pipe checked: classic pcap magic.
- Report: §9 live accuracy + diagnosis paragraph (aggregates only), §9 own-traffic parity, §11 live-gap limitation.
- Reproducible: `venv/bin/python scripts/diagnose_live_pcap.py demo/data/rehearsal.pcap` writes
  results/demo_live_diagnosis.json (git-ignored; parts accuracy, distributions, cf_clienthello, cf_fullsize, tau,
  category; `--parts` selects). Rerun Dec 18: every value used in report §9 unchanged. Changes vs the first
  (scratchpad) run: frac_minus1 p10/p90 now filled, key sizes_gt_1500_any_live_flow -> flows_with_size_gt_1448,
  new keys syn_mss, first_client_size_live, live_sizes; grammarly median top-1 probability 0.7254 (np.median; the
  first run took the upper middle value 0.7431; VALIDATION.md corrected to 0.73).

## Category-level evaluation (Dec 18, commit 26eae1c)
- scripts/verify_report_numbers.py --reuse-latency: new key `metrics_category_level` only (no other value changed).
  Test y_true / y_pred mapped service -> category_name (results/processed/label_map.json, 21 categories, all in test).
  Service-trained models evaluated at category level, not models trained on categories.
- Category accuracy / macro-F1: RF 0.7734 / 0.7533; MLP final 0.5661 ± 0.0031 / 0.5136 ± 0.0049 (n=5); MLP ablation
  0.6622 ± 0.0028 / 0.6126 ± 0.0037 (n=5); CNN 0.9020 ± 0.0023 / 0.8794 ± 0.0042 (n=3). CNN seed 1: 2,085 of 21,214
  service errors (9.8 %) stay inside the true category.
- Live (git-ignored): category top-1 30 / 170 (17.6 %) vs 20 at service level.
- Report: new §5.6 Category-level view; one sentence in §9. Checks: table cells vs JSON keys all match,
  tests/test_artifacts.py 8/8. The banned-phrase list is not stored in the repo; a scan for overclaiming words found
  no hits in the new text.

## Demo M4 (Dec 18, branch demo-m4) - DONE, reduced scope
- Scope decision (user): the RF second opinion is DROPPED from the live table. Reasons: the RF needs whole-flow
  statistics, so it predicts only after the flow ends (FIN/RST or up to 300 s idle / 319 s active timeout); its model
  file is ~1.2 GB (results/rf_train_eval.json -> saved_model.size_mb = 1,188.9 MB); its offline test macro-F1 is
  clearly below the CNN's (verified_numbers.json -> metrics.rf.test_macro_f1 0.6909 vs metrics.cnn.test_macro_f1
  0.8565 +- 0.0050). RF stays in the offline results panel (with RF, MLP, MLP ablation labelled, CNN). Recorded in
  docs/demo_design.md section 0 / 15 and report section 9 (one sentence; no other report change).
  Note: the M3 code never loaded the RF either (`rf_enabled` was a constant False, `rf` always null); M4 removes the
  dead fields (`rf` in flow_update, `rf_enabled` in status, RF column in the UI).
- PcapSource (demo/sources.py): pcapio -> capture Extractor -> Packet -> FlowTable (the LiveSource path without the
  JSON pipe), recorded timestamps, speed 1x / 2x / max (demo/config.yaml pcap.file / speed / max_packets_per_tick);
  missing file -> mode unavailable with the reason, not an error.
- Mode switching: POST /api/mode {"mode": live|pcap|dataset, "speed": optional}; 409 + reason if unavailable (the
  running mode stays), 400 for an unknown mode. Old source stopped, new FlowTable + Pipeline (KPIs reset), snapshot
  to every UI. GET /api/status?refresh=true re-checks availability (live = dumpcap -L permission probe).
- demo/capture.py `live`: SIGTERM handler -> KeyboardInterrupt -> finally stops dumpcap (before M4 a SIGTERM killed
  the capture child without stopping dumpcap). LiveSource.stop() reaps the child and joins its reader threads.
- tau: POST /api/config {"tau": x} (0.0-0.9, inference.tau_max; 400 otherwise); header slider; rows with top-1 < tau
  grey/italic with "?" (recomputed in the UI, so a new tau applies to shown rows), top-3 on hover; tau in the KPI
  row; footer "tau is a display rule, not a calibrated reject option".
- UI: three mode buttons (active highlighted; unavailable greyed out via aria-disabled with the reason in a tooltip
  and a visible line), PCAP speed selector. server --mode accepts pcap (--pcap, --pcap-speed).
- Tests: new demo/tests/test_modes.py 7/7 (synthetic pcap with documentation addresses: same final flows and CNN
  inputs as direct feeding at 1x / 2x / max, ticks 25 / 13 / 42; live -> pcap -> dataset -> pcap with a FAKE dumpcap:
  capture child reaped, fake dumpcap PID gone, no capture threads; unavailable pcap / live -> 409; tau endpoint;
  no rf keys, sklearn.ensemble not imported at start-up). All demo tests 65/65 (11 files), tests/test_artifacts.py 8/8.
- Manual smoke test (Dec 18, port 8765): start-up to first /api/status 3.10 s (DATASET stored_test, imports
  included; 3.64 s in the test's fresh interpreter). dataset -> pcap (rehearsal.pcap, 1x) -> live (en0) -> dataset
  via curl: all HTTP 200, KPIs reset each time; dumpcap + `demo.capture live` present only in LIVE, none after
  leaving LIVE and none after the server stopped.
- Not done in M4: progressive CNN at 10/20 packets (design section 6.3, optional), /api/flow PPI chart unchanged.

## Demo M5 (Dec 22, branch demo-m5) - DONE, one manual check open
- Latency display: flow table column "Latency (ms)" = `cnn.latency_ms` (wall time of the batch the flow was predicted
  in, demo/inference.py; batch size in the tooltip); KPI "Batch latency (CPU)" = running mean over inference
  batches (provisional included; each batch counted once, whatever its size). New stats key `latency_batches`. Below it the offline batched time per 1,000 flows and its thread count, read from
  results/verified_numbers.json `inference_cpu_1k` via /api/metrics. The two are not directly comparable (batch size).
- demo/VALIDATION.template.md (tracked): structure and commands of demo/VALIDATION.md, own-traffic values TBD, each
  cell with its JSON key (keys checked against the two git-ignored result files).
- README "Live demo" rewritten: requirements, QUIC, start, modes + fallback order, SNI, latency, privacy, live result
  (aggregates of report section 9; checked against results/demo_ipt_rounding.json `modes.floor`).
- docs/demo_design.md section 14: 13 of 14 items done with evidence (LIVE first-prediction time added in
  demo-warmup, below). OPEN, manual (user): 5-minute script on the presentation laptop and network.
- Tests (Dec 22): all demo tests 66/66 (11 files, 0 skipped; new test_batch_latency_per_flow_and_running_mean),
  tests/test_artifacts.py 8/8. The table row and KPI text were checked by running demo/web/app.js in node with a DOM
  stub; the page was NOT looked at in a browser, and LIVE capture was not started in M5.
- No training; report and results/ unchanged.

- Memory check (Dec 22; trigger: an unidentified Python process at 29 GB): NO unbounded growth, no fix needed.
  RSS (ps) falls when macOS compresses pages, so the physical footprint (`footprint`, includes compressed pages) was
  logged too. One reading WebSocket client connected. detail = flows behind /api/flow/{id} (`Pipeline.flows`).

  | run | time | flows seen | FlowTable | detail | RSS MB | footprint MB |
  |---|---|---|---|---|---|---|
  | DATASET 1x | 0 s | 0 | 0 | 0 | 608 | 371 |
  | DATASET 1x | 150 s | 299 | 7 | 299 | 392 | 373 |
  | DATASET 1x | 300 s | 599 | 5 | 599 | 43 | 374 |
  | then PCAP max | 335 s | 319 | 0 | 319 | 37 | 304 |
  | then PCAP max | 605 s | 319 | 0 | 319 | 39 | 303 |
  | stress: DATASET 50x | 30 s | 3,050 | 6 | 2,000 | 637 | 388 |
  | stress: DATASET 50x | 240 s | 24,043 | 4 | 2,000 | 435 | 390 |

  Bounds already in the code: open flows and detail store both `flows.max_flows` = 2000 (oldest evicted), category log
  300 s, LIVE queue 200,000 packets. Restarting PCAP every 15 s for 2 min: footprint 307-318 MB. LIVE not measured.
- FIXED (Dec 22, branch demo-ws-fix; was a known issue): a WebSocket client that stayed connected but stopped reading
  froze the pipeline for every client (tested > 50 s, no recovery). Now demo/ws_clients.py: one bounded queue
  (`server.ws_queue_max` 100, full -> that client's oldest messages dropped, then a fresh snapshot once it has caught
  up) and one sender task per client; a send slower than `server.ws_send_timeout_s` 2 s closes only that client.
  `DemoState.broadcast` never waits for a client. /api/status: `ws_clients`, `ws_clients_dropped`.
  - Test demo/tests/test_ws_clients.py 3/3: real server at 50x, one client that never reads + one normal client, 32 s.
  - Real server, DATASET, 61 s, non-reading client attached; normal client: 1x 59 stats, largest gap 1.36 s, 518 flow
    updates, stalled client dropped after 34-42 s (when the socket buffers were full); 50x 57 stats, largest gap 1.14 s,
    8,939 updates, dropped within 9 s. Ctrl-C stopped both servers in 1.0 s.
  - Reconnect: demo/web/app.js in node (DOM stub, real WebSocket), process suspended until dropped, then resumed:
    close 1006 -> banner -> reconnect after 2 s -> snapshot, stats and new flow updates. Not tried in a real browser.
  - Tests: all demo tests 69/69 (12 files, 0 skipped), tests/test_artifacts.py 8/8.

## Demo UI fixes (Dec 22, branch demo-ui-fix) - DONE
- Trigger: the user's test in a real browser (Chrome, ~2560 px). Long SNIs pushed Packets / prediction / confidence out of view.
- Flow table: `table-layout: fixed` with a width per column (three size steps: <= 1500, default, >= 2000 px); SNI and server
  text cut with an ellipsis, full text in the tooltip; the mapped class is on its own line below the SNI. Side panel goes
  below the table at <= 1200 px (before: 1100).
- KPI "Flows seen N / M open" compared two populations: `flows_seen` = flows with a ClientHello since the mode started;
  `open_flows` = every TCP flow in the FlowTable, also those without a ClientHello (older than the capture, or late packets
  after FIN/RST opening a new entry), kept until the 300 s idle timeout. Counting unchanged, new stats key
  `open_tls_flows`. UI: "TLS flows seen", "N of them still open", "TCP flows tracked: M (K without ClientHello)" + tooltip.
- DATASET: `server` = "n/a (dataset)" in table and detail (was the synthetic RFC 5737 address; demo/pipeline.py).
- New demo/tests/test_ui_layout.py: headless Chrome over DevTools, LIVE (stand-in capture child) / PCAP (synthetic) /
  DATASET at 1280, 1440, 2560 px with a 70-character SNI (DATASET: a 70-character stand-in label); checks column
  positions, tooltips and counters. Screenshots -> demo/screenshots/ (git-ignored). SKIPs without Chrome.
- Tests: all demo tests 71/71 (13 files, 0 skipped), tests/test_artifacts.py 8/8. Real LIVE capture not started.

## Demo warm-up and LIVE timing (Dec 22, branch demo-warmup) - DONE
- Server start: one CNN forward pass on a zero tensor (1, 3, 30) after loading (`CnnPredictor.warm_up`), result discarded,
  not in the KPIs; time logged once ("CNN warm-up inference: ... ms"). Not repeated on a mode switch.
- LIVE, site opened -> first prediction, timed by hand by the user (2026-12-22, before the warm-up existed): 4-5 s for the
  first site after server start, 1-2 s afterwards. Recorded in docs/demo_design.md section 14 (criterion done) and
  demo/VALIDATION.md section 7. Possible causes of the first case: cold first inference or the 5 s quiet trigger.
- Check (3 fresh processes each): cold first predict 1.0-26.8 ms, after warm-up 0.6-1.1 ms. So the cold inference does
  not explain 4-5 s, and the warm-up is not expected to shorten it noticeably. LIVE was not re-timed.
- Tests: all demo tests 72/72 (13 files, 0 skipped; new test_warm_up_runs_once_and_is_not_counted), test_artifacts 8/8.

## Presentation page (Dec 31, branch demo-present) - code DONE, deck export and manual check open
- scripts/export_slides.py: docs/presentation/deck.pdf -> docs/presentation/slides/slide-NN.png, 1920x1080, with
  pdftoppm (brew install poppler); PyMuPDF only as an optional fallback, not in requirements-demo.txt.
- GET /present[?live_after=6] (demo/present.py, demo/web/present.*): slides plus one live slide with the demo UI in
  an iframe that is loaded once, as /?theme=light (?theme=light|dark wins over the OS setting; plain / follows it). Entering the live slide never starts, switches or restarts a mode.
- No change to model, feature or inference code. README "Live demo" has the commands and keys.
- Tests: all demo tests 77/78 (14 files, 1 skipped: test_present.py::test_exported_deck, needs the exported deck),
  tests/test_artifacts.py 8/8.
- OPEN, manual (user): export the deck; check keyboard, focus and full screen on the presentation laptop.

## Public repo prep (Nov 11, not pushed)
- Not a git repo yet. .gitignore, README.md (results table ← scripts/update_readme_results.py), LICENSE (MIT, code only), NOTICE.md (CESNET-TLS22 CC BY 4.0 attribution + changes, Chart.js MIT).
- CNN prediction files (results/predictions/cnn_seed*_preds.npz) rewritten label-only (y_val/test_true/pred; labels checked identical), probability arrays dropped (never read); src/train_nn.py now saves labels only. MLP checkpoints moved results/temp_*.pt -> models/checkpoints/ (paths fixed in 5 scripts + report).
- Kept out of git: data/, models/rf.joblib, rf_preds.npz (52 MB, with probabilities), own captures (*.pcap*, demo/tests/fixtures/, demo/data/, demo/VALIDATION.md, results/demo_ipt_rounding.json). Tests needing them SKIP with the reason.
- docs/ann_fix_prompts.md moved from the repo root. Test IPs are synthetic: RFC 5737 documentation ranges, RFC 1918
  private (10.x) and loopback; no captured addresses.

## Never do
- Write a number from memory or hardcode one in a script; if unknown, write TBD.
- Overwrite logged results: use `train_nn.py --tag` for re-runs.
- Change train/test periods or leakage rules (APP/ID/SNI never inputs; fit scaler/filters/weights on train only).
- Reimplement transforms: use src/preprocess.py + artifacts/ (ppi_config, scaler, label_map).
- Use datazoo DataLoader workers in unguarded scripts (spawn hangs on macOS): set *_workers=0 and use `if __name__ == "__main__"`.
- Open venv/, data/, models/ directly; load them only by running code.
- Re-run training >5 min without asking (CNN ≈ 17 min/seed, RF ≈ 3 min).
