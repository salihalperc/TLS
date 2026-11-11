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

sd = torch.load("models/checkpoints/temp_final_mlp_seed1.pt", map_location="cpu")
torch.save({"config": {"model_type": "FlowMLPFinal (src/update_mlp_final.py)", "in_features": 11,
                       "num_classes": 183, "hidden_dims": [256, 128], "dropout": 0.0, "seed": 1},
            "state_dict": sd}, "models/mlp.pt")

V = json.load(open("results/verified_numbers.json"))
M = V["metrics"]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def stats(d):
    return {"mean": d["mean"], "std_ddof1": d["std_ddof1"], "n_seeds": d["n_seeds"]}


manifest = json.load(open("models/manifest.json"))
manifest.update({
    "cesnet_datazoo_version": md.version("cesnet-datazoo"),
    "metrics": {
        "random_forest": {"test_macro_f1": M["rf"]["test_macro_f1"], "test_accuracy": M["rf"]["test_accuracy"],
                          "n_runs": 1, "saved_model": "models/rf.joblib (deterministic re-fit; 99.54 % test agreement with the original run)"},
        "mlp": {"test_macro_f1": stats(M["mlp"]["test_macro_f1"]), "test_accuracy": stats(M["mlp"]["test_accuracy"]),
                "saved_model": "models/mlp.pt (seed 1)"},
        "1d_cnn": {"test_macro_f1": stats(M["cnn"]["test_macro_f1"]), "test_accuracy": stats(M["cnn"]["test_accuracy"]),
                   "saved_model": "models/cnn.pt (seed 1 retrain, see results/predictions/cnn_seed1_retrain_metrics.json)"},
    },
    "artifact_sha256_hashes": {
        **{f: sha(f"artifacts/{f}") for f in ["scaler.joblib", "feature_order.json", "ppi_config.json", "label_map.json"]},
        **{p: sha(p) for p in ["models/cnn.pt", "models/mlp.pt", "models/rf.joblib"] if os.path.exists(p)},
    },
})
json.dump(manifest, open("models/manifest.json", "w"), indent=2)
print(json.dumps(manifest, indent=2))
