"""
scripts/check_subset_reproducibility.py
Checks whether cesnet-datazoo's own size options (train_size=500000, val_known_size=200000,
test_known_size=200000, min_train_samples_per_app=500, default random_state=420) reproduce the class
composition of our processed splits (results/processed/*.npz). Writes results/subset_reproducibility.json.
"""
import os
import json
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    from cesnet_datazoo.datasets import CESNET_TLS22
    from cesnet_datazoo.config import DatasetConfig, AppSelection
    ds = CESNET_TLS22(data_root="data/CESNET-TLS22", size="XS", silent=True)
    ds.set_dataset_config_and_initialize(DatasetConfig(
        dataset=ds, apps_selection=AppSelection.ALL_KNOWN, train_period_name="W-2021-40",
        test_period_name="W-2021-41", train_size=500000, val_known_size=200000, test_known_size=200000,
        min_train_samples_per_app=500, train_workers=0, test_workers=0, val_workers=0))
    kac = ds.known_app_counts
    lm = json.load(open("artifacts/label_map.json"))
    zotero = next(int(k) for k, v in lm.items() if v["service_name"] == "zotero")
    out = {"datazoo_num_classes": ds.get_num_classes(), "splits": {}}
    for split, col in [("train", "Train"), ("val", "Validation"), ("test", "Test")]:
        ours = np.bincount(np.load(f"results/processed/{split}_data.npz")["y"], minlength=183)
        dz = np.array([int(kac[col].get(lm[str(i)]["service_name"], -1)) for i in range(183)])
        out["splits"][split] = {"datazoo_total": int(kac[col].sum()), "ours_total": int(ours.sum()),
                                "classes_with_identical_count": int((ours == dz).sum()),
                                "zotero_ours": int(ours[zotero]), "zotero_datazoo": int(dz[zotero])}
    out["conclusion"] = ("not reproduced" if any(v["classes_with_identical_count"] < 183 for v in out["splits"].values())
                         else "class composition reproduced")
    json.dump(out, open("results/subset_reproducibility.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
