"""
src/update_mlp_final.py
Final MLP (11 flow statistics, no dropout) over 5 seeds (1..5). Per seed writes:
  models/checkpoints/temp_final_mlp_seed{s}.pt   best-validation weights
  results/predictions/mlp_seed{s}_preds.npz      labels only (y_val_true/pred, y_test_true/pred)
  results/predictions/mlp_seed{s}_metrics.json   metrics, measured train time, epochs, best epoch,
                                                 max_epochs / patience_es (config.yaml nn.epochs / nn.patience_es)
  results/logs/mlp_final_seed{s}_log.csv         per-epoch validation macro-F1 and epoch time
models/manifest.json is NOT touched here; scripts/update_manifest.py rebuilds it from the verified numbers.
Run: venv/bin/python src/update_mlp_final.py
"""

import os
import json
import time
import yaml
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class FlowMLPFinal(nn.Module):
    def __init__(self, in_features: int = 11, num_classes: int = 183, hidden_dims: list = [256, 128]):
        super().__init__()
        layers = [
            nn.Linear(in_features, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], num_classes)
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def update_mlp_final(config_path: str = "config.yaml"):
    # Stopping rule shared with the CNN (src/train_nn.py): config.yaml nn.epochs and nn.patience_es
    with open(config_path, "r", encoding="utf-8") as f:
        nn_cfg = yaml.safe_load(f)["nn"]
    max_epochs = int(nn_cfg["epochs"])
    patience_es = int(nn_cfg["patience_es"])

    processed_dir = "results/processed"
    pred_dir = "results/predictions"
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)

    train_npz = np.load(os.path.join(processed_dir, "train_data.npz"))
    val_npz = np.load(os.path.join(processed_dir, "val_data.npz"))
    test_npz = np.load(os.path.join(processed_dir, "test_data.npz"))

    X_train, y_train = train_npz["X_flow"], train_npz["y"]
    X_val, y_val = val_npz["X_flow"], val_npz["y"]
    X_test, y_test = test_npz["X_flow"], test_npz["y"]

    with open(os.path.join(processed_dir, "meta.json"), "r", encoding="utf-8") as f:
        num_classes = json.load(f)["num_classes"]
    classes = np.arange(num_classes)
    assert set(np.unique(y_train)) == set(classes), "every class must have train flows"
    os.makedirs("results/logs", exist_ok=True)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.int64)), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.int64)), batch_size=512, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.int64)), batch_size=512, shuffle=False)

    mlp_test_f1s, mlp_accs = [], []

    print("Training the final MLP (no dropout) with 5 seeds...")

    for seed in range(1, 6):
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = FlowMLPFinal(in_features=11, num_classes=num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

        best_val_f1 = 0.0
        best_epoch = None
        patience_counter = 0
        log = []
        t_start = time.perf_counter()

        for epoch in range(1, max_epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

            # Validation
            model.eval()
            val_preds, val_targets = [], []
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    val_preds.extend(model(bx).argmax(dim=1).cpu().numpy())
                    val_targets.extend(by.cpu().numpy())

            val_f1 = f1_score(val_targets, val_preds, average="macro")
            log.append({"epoch": epoch, "val_macro_f1": val_f1, "epoch_time": time.perf_counter() - t_ep})
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                patience_counter = 0
                torch.save(model.state_dict(), f"models/checkpoints/temp_final_mlp_seed{seed}.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience_es:
                    break

        train_time = time.perf_counter() - t_start
        pd.DataFrame(log).to_csv(f"results/logs/mlp_final_seed{seed}_log.csv", index=False)

        # Evaluation with the best-validation checkpoint
        model.load_state_dict(torch.load(f"models/checkpoints/temp_final_mlp_seed{seed}.pt"))
        model.eval()
        test_preds, val_best_preds = [], []
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                test_preds.extend(model(bx).argmax(dim=1).cpu().numpy())
            for bx, by in val_loader:
                val_best_preds.extend(model(bx.to(device)).argmax(dim=1).cpu().numpy())

        test_f1 = f1_score(y_test, test_preds, average="macro")
        test_acc = accuracy_score(y_test, test_preds)
        test_wf1 = f1_score(y_test, test_preds, average="weighted")

        mlp_test_f1s.append(test_f1)
        mlp_accs.append(test_acc)

        # Save Seed Prediction NPZ & JSON
        np.savez_compressed(os.path.join(pred_dir, f"mlp_seed{seed}_preds.npz"), y_val_true=y_val,
                            y_val_pred=np.array(val_best_preds), y_test_true=y_test, y_test_pred=np.array(test_preds))
        with open(os.path.join(pred_dir, f"mlp_seed{seed}_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({
                "val_macro_f1": float(best_val_f1),
                "test_macro_f1": float(test_f1),
                "test_accuracy": float(test_acc),
                "test_weighted_f1": float(test_wf1),
                "train_time_sec": float(train_time),            # measured (perf_counter), all epochs
                "max_epochs": max_epochs,                     # config.yaml nn.epochs
                "patience_es": patience_es,                   # config.yaml nn.patience_es
                "epochs_run": len(log),
                "best_val_epoch": best_epoch,
                "device": str(device),
            }, f, indent=2)

        print(f"  ✔ Seed {seed} -> Val Macro-F1: {best_val_f1:.4f} | Test Macro-F1: {test_f1:.4f}")

    print(f"\n✅ 5-seed run finished. Mean test macro-F1: {np.mean(mlp_test_f1s):.4f} ± {np.std(mlp_test_f1s, ddof=1):.4f} (sample std)")


if __name__ == "__main__":
    update_mlp_final()