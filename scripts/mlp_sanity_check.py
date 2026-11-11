"""
scripts/mlp_sanity_check.py
Task 4: Sanity check and ablation analysis for MLP model on CESNET-TLS22 dataset.
Verifies standardization, class weights, seed variations, and evaluates MLP variants.
Generates results/mlp_sanity.csv.
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class FlowMLP(nn.Module):
    def __init__(self, in_features: int = 11, num_classes: int = 183, hidden_dims: list = [256, 128], dropout: float = 0.2):
        super().__init__()
        layers = []
        curr = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(curr, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            curr = h
        layers.append(nn.Linear(curr, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_sanity_checks():
    os.makedirs("results", exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)
    processed_dir = "results/processed"

    print("=======================================================")
    print("                TASK 4 SANITY CHECKS                   ")
    print("=======================================================")

    # Load Data
    train_npz = np.load(os.path.join(processed_dir, "train_data.npz"))
    val_npz = np.load(os.path.join(processed_dir, "val_data.npz"))
    test_npz = np.load(os.path.join(processed_dir, "test_data.npz"))

    X_train, y_train = train_npz["X_flow"], train_npz["y"]
    X_val, y_val = val_npz["X_flow"], val_npz["y"]
    X_test, y_test = test_npz["X_flow"], test_npz["y"]

    num_classes = len(np.unique(y_train))

    # 1. Input Standardization Check
    means = np.mean(X_train[:, :3], axis=0)
    stds = np.std(X_train[:, :3], axis=0)
    print("\n1. GİRDİ STANDARTLAŞTIRMA KONTROLÜ (İlk 3 Sütun):")
    print(f"   Means: {np.round(means, 4)}")
    print(f"   Stds:  {np.round(stds, 4)}")

    # 2. Class Weight Application Check
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    print("\n2. SINIF AĞIRLIKLARI (Class Weights) KONTROLÜ:")
    print(f"   Toplam Sınıf: {len(weights)} | Min Ağırlık: {weights.min():.4f} | Max Ağırlık: {weights.max():.4f}")

    # 3. Seed Randomness Check
    print("\n3. SEED İLKLENDİRME KONTROLÜ (5 Seed için İlk 5 Ağırlık):")
    for seed in range(1, 6):
        torch.manual_seed(seed)
        model_tmp = FlowMLP(in_features=11, num_classes=num_classes)
        first_w = model_tmp.net[0].weight.data.flatten()[:5].cpu().numpy()
        print(f"   Seed {seed}: {np.round(first_w, 5)}")

    print("\n=======================================================\n")

    # Data Loaders
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.int64))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.int64))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.int64))

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    results_list = []

    def train_eval_mlp(variant_name: str, lr: float = 0.001, dropout: float = 0.2, max_epochs: int = 30, patience: int = 3, seed: int = 42):
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = FlowMLP(in_features=11, num_classes=num_classes, dropout=dropout).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        best_val_f1 = 0.0
        patience_counter = 0
        final_train_loss = 0.0
        best_epoch = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            total_loss = 0.0
            all_train_preds, all_train_targets = [], []

            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(by)
                preds = out.argmax(dim=1).cpu().numpy()
                all_train_preds.extend(preds)
                all_train_targets.extend(by.cpu().numpy())

            train_loss = total_loss / len(train_dataset)
            train_f1 = f1_score(all_train_targets, all_train_preds, average="macro")

            # Validation
            model.eval()
            val_preds, val_targets = [], []
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    out = model(bx)
                    preds = out.argmax(dim=1).cpu().numpy()
                    val_preds.extend(preds)
                    val_targets.extend(by.cpu().numpy())

            val_f1 = f1_score(val_targets, val_preds, average="macro")

            if val_f1 > best_val_f1 + 1e-4:
                best_val_f1 = val_f1
                patience_counter = 0
                best_epoch = epoch
                final_train_loss = train_loss
                torch.save(model.state_dict(), f"models/checkpoints/temp_{variant_name}.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # Final Evaluation on Test
        if os.path.exists(f"models/checkpoints/temp_{variant_name}.pt"):
            model.load_state_dict(torch.load(f"models/checkpoints/temp_{variant_name}.pt"))

        model.eval()
        test_preds, test_targets = [], []
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                test_preds.extend(out.argmax(dim=1).cpu().numpy())
                test_targets.extend(by.cpu().numpy())

        test_f1 = f1_score(test_targets, test_preds, average="macro")

        return {
            "Variant": variant_name,
            "Train_Macro_F1": round(float(train_f1), 4),
            "Val_Macro_F1": round(float(best_val_f1), 4),
            "Test_Macro_F1": round(float(test_f1), 4),
            "Early_Stop_Epoch": best_epoch,
            "Final_Train_Loss": round(float(final_train_loss), 4),
        }

    # --- Run Experiments ---
    print("MLP Varyasyonları Eğitiliyor ve Değerlendiriliyor...")

    # 1. Current MLP
    res_curr = train_eval_mlp("1_Current_MLP", lr=0.001, dropout=0.2, max_epochs=30, patience=3)
    results_list.append(res_curr)
    print(f"✔ 1. Current MLP -> Val F1: {res_curr['Val_Macro_F1']}, Test F1: {res_curr['Test_Macro_F1']}")

    # 2. Logistic Regression (sklearn)
    print("✔ 2. Logistic Regression eğitiliyor...")
    clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    clf.fit(X_train, y_train)
    lr_train_preds = clf.predict(X_train)
    lr_val_preds = clf.predict(X_val)
    lr_test_preds = clf.predict(X_test)

    res_lr = {
        "Variant": "2_Logistic_Regression",
        "Train_Macro_F1": round(float(f1_score(y_train, lr_train_preds, average="macro")), 4),
        "Val_Macro_F1": round(float(f1_score(y_val, lr_val_preds, average="macro")), 4),
        "Test_Macro_F1": round(float(f1_score(y_test, lr_test_preds, average="macro")), 4),
        "Early_Stop_Epoch": "N/A",
        "Final_Train_Loss": "N/A",
    }
    results_list.append(res_lr)

    # 3. MLP Without Dropout
    res_nodrop = train_eval_mlp("3_MLP_No_Dropout", lr=0.001, dropout=0.0, max_epochs=30, patience=3)
    results_list.append(res_nodrop)
    print(f"✔ 3. MLP No Dropout -> Val F1: {res_nodrop['Val_Macro_F1']}, Test F1: {res_nodrop['Test_Macro_F1']}")

    # 4. MLP High Patience (3x Max Epochs, Patience=10)
    res_pat = train_eval_mlp("4_MLP_Patience10_Epochs90", lr=0.001, dropout=0.2, max_epochs=90, patience=10)
    results_list.append(res_pat)
    print(f"✔ 4. MLP Patience 10 -> Val F1: {res_pat['Val_Macro_F1']}, Test F1: {res_pat['Test_Macro_F1']}")

    # 5. MLP High LR (x3)
    res_hlr = train_eval_mlp("5_MLP_High_LR_0.003", lr=0.003, dropout=0.2, max_epochs=30, patience=3)
    results_list.append(res_hlr)
    print(f"✔ 5. MLP High LR -> Val F1: {res_hlr['Val_Macro_F1']}, Test F1: {res_hlr['Test_Macro_F1']}")

    # 6. MLP Low LR (/3)
    res_llr = train_eval_mlp("6_MLP_Low_LR_0.00033", lr=0.00033, dropout=0.2, max_epochs=30, patience=3)
    results_list.append(res_llr)
    print(f"✔ 6. MLP Low LR -> Val F1: {res_llr['Val_Macro_F1']}, Test F1: {res_llr['Test_Macro_F1']}")

    # Create CSV Table
    df_results = pd.DataFrame(results_list)
    out_csv = "results/mlp_sanity.csv"
    df_results.to_csv(out_csv, index=False)

    print("\n=======================================================")
    print("             MLP SANITY CHECK RESULTS TABLE            ")
    print("=======================================================")
    print(df_results.to_string(index=False))
    print(f"\n✅ Sonuçlar {out_csv} dosyasına başarıyla kaydedildi.")


if __name__ == "__main__":
    run_sanity_checks()