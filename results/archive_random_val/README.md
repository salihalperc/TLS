# Archived run: random validation split (superseded)

Results of the first version of the project, kept for comparison (not deleted). In that version the validation set
was a random 20 % split of W-2021-40 (datazoo `SPLIT_FROM_TRAIN`), so train and validation flows came from the same
days, and the 500,000 / 200,000 / 200,000 subsample could not be regenerated (the subsampling code was lost).

The current run uses a chronological split (train = W-2021-40 Mon-Sat, validation = Sun 2021-10-10, test =
W-2021-41), built reproducibly by `src/preprocess.py`; see `docs/project_report.md` ("What changed and why").

| Path | Content |
| --- | --- |
| `verified_numbers.json`, `run_details.json`, `*.json`, `*.csv` | metrics and checks of the old run |
| `predictions/`, `logs/`, `tables/`, `figures/` | old predictions (labels only), training logs, tables, figures |
| `fixtures/parity_500.npz` | old preprocessing-parity fixture |
| `processed/meta.json` | old class list and class weights; the npz arrays are NOT in this folder in git (see commit 53e2bb7, `results/processed/*.npz`) |
| `artifacts/`, `models/` | old frozen artifacts and model weights (`models/rf.joblib` and `predictions/rf_preds.npz` are local only) |
| `scripts/` | scripts that only diagnosed the old split (scaler recovery, subset reproducibility, flow-feature diffs) |

Scripts and paths inside these files refer to their original locations (`results/...`, `artifacts/...`).
