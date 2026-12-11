"""
scripts/update_manifest.py
1. Writes models/mlp.pt = {"config", "state_dict"} from the final no-dropout MLP checkpoint (seed 1,
   models/checkpoints/temp_final_mlp_seed1.pt) - previously models/mlp.pt held only a config dict.
2. Refreshes models/manifest.json: metrics from results/verified_numbers.json (mean, sample std ddof=1,
   n_seeds), installed cesnet-datazoo version, and SHA-256 of every artifact and saved model.
"""
import os
import json
import hashlib
import importlib.metadata as md

import torch

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

META = json.load(open("results/processed/meta.json"))
sd = torch.load("models/checkpoints/temp_final_mlp_seed1.pt", map_location="cpu")
torch.save({"config": {"model_type": "FlowMLPFinal (src/update_mlp_final.py)", "in_features": META["flow_feature_dim"],
                       "num_classes": META["num_classes"], "hidden_dims": [256, 128], "dropout": 0.0, "seed": 1},
            "state_dict": sd}, "models/mlp.pt")

V = json.load(open("results/verified_numbers.json"))
M = V["metrics"]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def stats(d):
    return {"mean": d["mean"], "std_ddof1": d["std_ddof1"], "n_seeds": d["n_seeds"]}


RFE = json.load(open("results/rf_train_eval.json"))
CNN_TAG = torch.load("models/cnn.pt", map_location="cpu")["config"].get("tag")
manifest = json.load(open("models/manifest.json"))
manifest.update({
    "test_period": META["data_config"]["test_period_name"],
    "num_classes": META["num_classes"],
    "cesnet_datazoo_version": md.version("cesnet-datazoo"),
    "metrics": {
        "random_forest": {"test_macro_f1": M["rf"]["test_macro_f1"], "test_accuracy": M["rf"]["test_accuracy"],
                          "n_runs": 1, "saved_model": f"models/rf.joblib (re-fit by scripts/rf_train_eval.py; reproduces "
                                        f"{RFE['reproduces_saved_test_preds_fraction']:.4f} of src/train_rf.py test predictions)"},
        "mlp": {"test_macro_f1": stats(M["mlp"]["test_macro_f1"]), "test_accuracy": stats(M["mlp"]["test_accuracy"]),
                "saved_model": "models/mlp.pt (seed 1)"},
        "1d_cnn": {"test_macro_f1": stats(M["cnn"]["test_macro_f1"]), "test_accuracy": stats(M["cnn"]["test_accuracy"]),
                   "saved_model": f"models/cnn.pt (copy of models/cnn_seed1.pt, tag {CNN_TAG}; seed 1 fixed in advance as the demo model)"},
    },
    "artifact_sha256_hashes": {
        **{f: sha(f"artifacts/{f}") for f in ["scaler.joblib", "feature_order.json", "ppi_config.json", "label_map.json"]},
        **{p: sha(p) for p in ["models/cnn.pt", "models/mlp.pt", "models/rf.joblib"] if os.path.exists(p)},
    },
})
json.dump(manifest, open("models/manifest.json", "w"), indent=2)
print(json.dumps(manifest, indent=2))
