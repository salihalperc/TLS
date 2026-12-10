# Project status (2026-11-07)

## Source of truth (cite these, nothing else)
- `results/verified_numbers.json` ← `scripts/verify_report_numbers.py --with-datazoo`: splits, class counts/weights, all CNN/MLP metrics (mean ± sample std, n seeds), epochs/times, params, MLP+CNN train F1, latency (key `inference_cpu_1k`), confused pairs, datazoo facts.
- `results/rf_train_eval.json` ← `scripts/rf_train_eval.py`: RF train F1, RF latency, re-fit agreement; also writes `models/rf.joblib`, `results/predictions/rf_refit_preds.npz`.
- `results/preprocessing_parity.json` ← `scripts/check_preprocessing_parity.py`: raw→tensor parity, recovered scaler.
- `results/demo_ppi_facts.json` ← `scripts/check_demo_ppi_facts.py`: max in-PPI gap, IPT resolution, PPI_ROUNDTRIPS rule (all stored splits).
- `artifacts/` (label_map, scaler, ppi_config, feature_order) and `models/manifest.json` (metrics + SHA-256 of artifacts/models).
- Derived (regenerate, don't edit by hand): `results/run_details.json`, `results/tables/*`, figures ← `scripts/regenerate_outputs.py`; manifest ← `scripts/update_manifest.py`.
- Check everything: `venv/bin/python tests/test_artifacts.py` (8 tests; ~70 s, RF load dominates).
- Demo tests: `for t in demo/tests/test_*.py; do venv/bin/python $t; done` (10 files; no pytest in venv; SKIP is reported, never counted as pass). Demo deps: `requirements-demo.txt`; capture needs Wireshark (dumpcap, tshark).

## Verified
- Target service (APP), 183 classes = 186 datazoo known apps minus 3 removed by <500 rule on full train counts (apple-push, ctu-kosapi, eidentita).
- Splits 500k/200k/200k (train/val 71.4/28.6, not 80/20). Val = datazoo split-from-train, random_state 420. Subsampling code missing; datazoo size options do not reproduce it.
- Seeds: CNN n=3, MLP n=5, RF n=1. CNN test macro-F1 0.8485 ± 0.0028.
- CNN uses weighted CE (1/sqrt(n_c), mean 1); MLP sklearn 'balanced'; RF balanced_subsample.
- Labels mapped to real names via datazoo encoder + servicemap.csv (count correlation r = 1.00000).
- CNN seed-1 retrain reproduces logged run exactly (100 % test preds); train F1 0.9131.
- Row-level parity on 26,045 matched raw test flows: build_cnn_tensor max abs diff 0.0, CNN preds 100 %; flow vectors 4.8e-7 with recovered scaler, MLP 100 % (500 flows).
- PPI_ROUNDTRIPS = number of +1 packets directly followed by a -1 packet: matches 100 % of stored train (500k), val (200k), test (200k) flows (scaler inverted; results/demo_ppi_facts.json). PPI_LEN = payload packets in PPI, 100 %.
- Stored IPTs are whole ms: 100 % of real-packet ipt values equal float32(log1p(integer)) in all splits; first ipt always 0. Non-first exact-zero share 48.4 % (train) / 49.0 % (test).
- Max in-PPI gap: train 284,793 ms, val 256,204 ms, test 198,195 ms. A 30 s idle timeout would split 1,960 train / 978 test flows → demo idle timeout set to 285 s.

## Fixed
- label_map.json (was Service_<code>); build_label_map.py rewritten.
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
- IPT quantisation rule (floor / round / difference of ms-truncated timestamps) cannot be determined from integer data; demo uses `ipt_rounding: floor` provisionally (demo/config.yaml). Sources: ipfixprobe PSTATS stores `struct timeval` (us) per packet and exports raw timestamps (src/plugins/process/pstats/src/pstats.hpp, commit 1a80553); datazoo reads PPI already as ms IPT; the conversion step is not published. Decided on own traffic in M3 (task in demo_design.md §15).
- Demo BYTES/PACKETS = IP length / count over all packets per direction: definition unverified (RF input only).
- zotero has 0 test flows; CNN seed 3 wall-clock anomaly (28,806 s); RF overfits (train 0.9995 vs val 0.7223).
- Demo: docs/demo_design.md exists. M0 done; M1 done (demo/flows.py, features.py, sources.py DatasetSource, config.yaml, 3 test files, 23 tests pass). Quiet trigger added (5 s, provisional predictions). M2 done (inference.py, pipeline.py, server.py, web UI in DATASET mode; 7 test files, 36 tests pass). Run: `venv/bin/python -m demo.server` → http://127.0.0.1:8000. Live running accuracy in the UI is a demo counter, not a report number. M3 done (Nov 11): demo/capture.py (dumpcap → metadata JSON lines), pcapio.py, tls_sni.py, sni_map.py (+ artifacts/sni_domains.json ← scripts/build_sni_map.py), LiveSource, `--mode live`, demo/run_demo.sh (permission check + exact fix; `--sudo-capture`), eval_pcap.py; 10 test files, 55 pass, 2 skipped (own-traffic fixture `demo/tests/fixtures/live_parity.pcap` not recorded yet). Live parity vs tshark proven on a synthetic pcap only; own-traffic parity, rehearsal pcap and the ipt_rounding choice are open. M4 next, after review.

## Chronological validation rebuild (Nov 11, branch chrono-val) - AT THE GATE (step 4 of 9)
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
  docs/project_report.md:83 is stale (≤ 30 epochs, patience 3); fix in step 6 from the metrics files.
- Until step 6, artifacts/ and models/ are still the archived set (old class index order), so tests that combine them
  with the new processed data or with archived files fail; this is expected and resolved in steps 6-8.

## Public repo prep (Nov 11, not pushed)
- Not a git repo yet. .gitignore, README.md (results table ← scripts/update_readme_results.py), LICENSE (MIT, code only), NOTICE.md (CESNET-TLS22 CC BY 4.0 attribution + changes, Chart.js MIT).
- CNN prediction files (results/predictions/cnn_seed*_preds.npz) rewritten label-only (y_val/test_true/pred; labels checked identical), probability arrays dropped (never read); src/train_nn.py now saves labels only. MLP checkpoints moved results/temp_*.pt -> models/checkpoints/ (paths fixed in 5 scripts + report).
- Kept out of git: data/, models/rf.joblib, rf_preds.npz (52 MB, with probabilities), own captures (*.pcap*, demo/tests/fixtures/, demo/data/, demo/VALIDATION.md, results/demo_ipt_rounding.json). Tests needing them SKIP with the reason.
- docs/ann_fix_prompts.md moved from the repo root. Synthetic test IPs now in documentation ranges (RFC 5737).

## Never do
- Write a number from memory or hardcode one in a script; if unknown, write TBD.
- Overwrite logged results: use `train_nn.py --tag` for re-runs.
- Change train/test periods or leakage rules (APP/ID/SNI never inputs; fit scaler/filters/weights on train only).
- Reimplement transforms: use src/preprocess.py + artifacts/ (ppi_config, scaler, label_map).
- Use datazoo DataLoader workers in unguarded scripts (spawn hangs on macOS): set *_workers=0 and use `if __name__ == "__main__"`.
- Open venv/, data/, models/ directly; load them only by running code.
- Re-run training >5 min without asking (CNN ≈ 17 min/seed, RF ≈ 3 min).
