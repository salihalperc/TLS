# Third-party data and code

## CESNET-TLS22 (CC BY 4.0)

Dataset: *CESNET-TLS22: a large dataset for fine-grained classification of TLS services*, Jan Luxemburk and
Tomáš Čejka, Zenodo, DOI [10.5281/zenodo.7730771](https://doi.org/10.5281/zenodo.7730771) and
[10.5281/zenodo.10610895](https://doi.org/10.5281/zenodo.10610895).
License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The raw dataset is not included in this repository (`data/` is git-ignored; cesnet-datazoo downloads it).

Files in this repository derived from the dataset, and what was changed:

| File(s) | Derived from | Changes |
| --- | --- | --- |
| `results/processed/{train,val,test}_data.npz` | datazoo "XS" splits, W-2021-40 / W-2021-41 | subsampled to 500,000 / 200,000 / 200,000 flows, classes with < 500 train flows removed, PPI transformed (log1p ms, size / 1500), 11 flow statistics standard-scaled |
| `results/fixtures/parity_500.npz` | 500 test flows | raw PPI and flow statistics of matched flows, for the parity tests |
| `results/processed/meta.json`, `artifacts/label_map.json`, `artifacts/scaler.joblib` | dataset metadata, `servicemap.csv`, training data | class index → service name / category; scaler fitted on training data |
| `artifacts/sni_domains.json` | `servicemap.csv` (column Domains) | domain patterns per service tag, for the demo's reference label |
| `results/predictions/*.npz`, `results/*.csv`, `results/*.json`, `results/figures/*` | test / validation labels | model predictions, metrics, tables and plots computed in this project |

These derived files are redistributed under CC BY 4.0. No endorsement by the dataset authors is implied.

## Chart.js 4.4.1 (MIT)

`demo/web/vendor/chart.umd.min.js`, © Chart.js Contributors, MIT License, <https://github.com/chartjs/Chart.js>.
