"""
Training script for PyTorch Neural Networks (MLP and 1D-CNN) on CESNET-TLS22.
Executes training for a specified model ('mlp', 'cnn' or 'mlp_final') and seed.
Logs per-epoch metrics to CSV and saves predictions and model evaluation stats.
'mlp_final' = MLP ablation: the final MLP architecture (FlowMLPFinal, no dropout, imported from
src/update_mlp_final.py) on the 11 standardised flow features, trained with exactly the CNN settings below
(Adam, nn.lr, nn.weight_decay, ReduceLROnPlateau, nn.batch_size, meta.json class weights, config stopping rule).
It refuses to run if any of its output files already exists.
"""

import os
import time
import json
import yaml
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score

from models import FlowMLP, PacketCNN1D, count_parameters
from update_mlp_final import FlowMLPFinal


def set_seed(seed: int) -> None:
    """Sets all random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def train_neural_network(model_type: str, seed: int, config_path: str = "config.yaml",
                         tag: str = None, save_model: str = None) -> None:
    """
    Trains MLP or 1D-CNN model according to Section 7 settings.
    tag: output file prefix (default "<model>_seed<seed>"), so re-runs need not overwrite logged runs.
    save_model: if given, saves {"config", "state_dict"} of the evaluated weights to this path.
    """
    tag = tag or f"{model_type}_seed{seed}"
    set_seed(seed)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    nn_cfg = config["nn"]
    processed_dir = config["preprocessing"]["processed_dir"]
    pred_dir = "results/predictions"
    log_dir = "results/logs"

    if model_type == "mlp_final":
        # ablation outputs must never overwrite an existing file: check all targets before any training
        targets = [os.path.join(pred_dir, f"{tag}_preds.npz"), os.path.join(pred_dir, f"{tag}_metrics.json"),
                   os.path.join(log_dir, f"{tag}_log.csv")] + ([save_model] if save_model else [])
        existing = [t for t in targets if os.path.exists(t)]
        if existing:
            raise SystemExit(f"Refusing to run: output file(s) already exist: {existing}")

    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"\n--- Training {model_type.upper()} | Seed: {seed} | Device: {device} ---")

    # Load preprocessed arrays
    train_data = np.load(os.path.join(processed_dir, "train_data.npz"))
    val_data = np.load(os.path.join(processed_dir, "val_data.npz"))
    test_data = np.load(os.path.join(processed_dir, "test_data.npz"))

    with open(os.path.join(processed_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    num_classes = meta["num_classes"]
    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32).to(device)

    # Select input data according to model type
    if model_type == "mlp":
        X_train, X_val, X_test = train_data["X_flow"], val_data["X_flow"], test_data["X_flow"]
        model = FlowMLP(in_features=X_train.shape[1], num_classes=num_classes).to(device)
    elif model_type == "cnn":
        X_train, X_val, X_test = train_data["X_ppi"], val_data["X_ppi"], test_data["X_ppi"]
        model = PacketCNN1D(in_channels=3, num_classes=num_classes).to(device)
    elif model_type == "mlp_final":
        X_train, X_val, X_test = train_data["X_flow"], val_data["X_flow"], test_data["X_flow"]
        model = FlowMLPFinal(in_features=X_train.shape[1], num_classes=num_classes).to(device)
    else:
        raise ValueError("Model type must be 'mlp', 'cnn' or 'mlp_final'")

    y_train, y_val, y_test = train_data["y"], val_data["y"], test_data["y"]
    num_params = count_parameters(model)
    print(f"Model: {model_type.upper()} | Trainable Parameters: {num_params:,}")

    # Build PyTorch DataLoaders
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))

    batch_size = nn_cfg["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(nn_cfg["lr"]), weight_decay=float(nn_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=nn_cfg["patience_lr"]
    )

    best_val_f1 = 0.0
    best_epoch = None
    best_model_weights = None
    no_improve_epochs = 0
    logs = []

    t_start = time.time()

    for epoch in range(1, nn_cfg["epochs"] + 1):
        t_epoch_start = time.time()
        
        # Training Phase
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(by)
        train_loss /= len(train_ds)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_preds_list = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss += loss.item() * len(by)
                val_preds_list.extend(torch.argmax(logits, dim=1).cpu().numpy())

        val_loss /= len(val_ds)
        val_preds_arr = np.array(val_preds_list)
        val_acc = accuracy_score(y_val, val_preds_arr)
        val_f1 = f1_score(y_val, val_preds_arr, average="macro")

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_f1)
        epoch_time = time.time() - t_epoch_start

        logs.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "lr": current_lr,
            "epoch_time": epoch_time
        })

        print(f"Epoch {epoch:02d}/{nn_cfg['epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f} | LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")

        # Checkpoint Best Model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            # deep copy: state_dict() returns references that later epochs update in place (the bug in the
            # archived random-split run, which therefore evaluated last-epoch weights)
            best_model_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        # Early Stopping
        if no_improve_epochs >= nn_cfg["patience_es"]:
            print(f"Early stopping triggered at epoch {epoch} (Validation Macro-F1 did not improve for {nn_cfg['patience_es']} epochs).")
            break

    train_time = time.time() - t_start

    # Save epoch logs to CSV
    log_df = pd.DataFrame(logs)
    log_df.to_csv(os.path.join(log_dir, f"{tag}_log.csv"), index=False)

    # Restore the best-validation-epoch weights (deep copy, see above) and perform the final evaluation
    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)

    model.eval()

    # Measure inference time on 1k flows
    sample_1k = torch.tensor(X_test[:1000], dtype=torch.float32).to(device)
    t_inf_start = time.time()
    with torch.no_grad():
        _ = model(sample_1k)
    inference_time_1k = time.time() - t_inf_start

    # Function to get predictions and probabilities
    def evaluate_split(loader: DataLoader):
        preds_list, proba_list = [], []
        with torch.no_grad():
            for bx, _ in loader:
                bx = bx.to(device)
                logits = model(bx)
                probs = torch.softmax(logits, dim=1)
                preds_list.extend(torch.argmax(logits, dim=1).cpu().numpy())
                proba_list.extend(probs.cpu().numpy())
        return np.array(preds_list), np.array(proba_list, dtype=np.float32)

    val_preds, val_proba = evaluate_split(val_loader)
    test_preds, test_proba = evaluate_split(test_loader)
    train_preds, _ = evaluate_split(DataLoader(train_ds, batch_size=batch_size, shuffle=False))
    final_train_f1 = f1_score(y_train, train_preds, average="macro")

    final_val_f1 = f1_score(y_val, val_preds, average="macro")
    final_test_f1 = f1_score(y_test, test_preds, average="macro")
    final_test_acc = accuracy_score(y_test, test_preds)
    final_test_weighted_f1 = f1_score(y_test, test_preds, average="weighted")

    print(f"\n--- {model_type.upper()} (Seed {seed}) Final Summary ---")
    print(f"Training Time: {train_time:.2f}s | Val F1: {final_val_f1:.4f} | Test F1: {final_test_f1:.4f} | Test Acc: {final_test_acc:.4f}")

    # Save predictions: labels only. Full softmax probabilities (200,000 x 183 per split) made each file ~281 MB
    # and were never read; they were dropped for the public repository.
    np.savez_compressed(
        os.path.join(pred_dir, f"{tag}_preds.npz"),
        y_val_true=y_val, y_val_pred=val_preds,
        y_test_true=y_test, y_test_pred=test_preds
    )

    metrics = {
        "model_name": model_type.upper(),
        "seed": seed,
        "num_params": num_params,
        "train_time_sec": train_time,
        "inference_time_1k_sec": inference_time_1k,
        "train_macro_f1": float(final_train_f1),
        "epochs_run": int(len(logs)),
        "best_val_epoch": best_epoch,
        "evaluated_weights": "best validation macro-F1 epoch (deep-copied state_dict)",
        "device": str(device),
        "val_macro_f1": float(final_val_f1),
        "test_macro_f1": float(final_test_f1),
        "test_accuracy": float(final_test_acc),
        "test_weighted_f1": float(final_test_weighted_f1)
    }

    with open(os.path.join(pred_dir, f"{tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if save_model:
        if model_type == "cnn":
            cfg = {"model_type": "PacketCNN1D", "in_channels": 3, "seq_len": int(X_train.shape[2])}
        elif model_type == "mlp_final":
            cfg = {"model_type": "FlowMLPFinal", "in_features": int(X_train.shape[1]),
                   "training_settings": "src/train_nn.py (CNN settings)"}
        else:
            cfg = {"model_type": "FlowMLP", "in_features": int(X_train.shape[1])}
        cfg.update({"num_classes": num_classes, "seed": seed, "tag": tag})
        os.makedirs(os.path.dirname(save_model) or ".", exist_ok=True)
        torch.save({"config": cfg, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                   save_model)
        print(f"Saved model to {save_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["mlp", "cnn", "mlp_final"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tag", type=str, default=None, help="output file prefix (default <model>_seed<seed>)")
    parser.add_argument("--save-model", type=str, default=None, help="path to save state_dict + config")
    args = parser.parse_args()

    train_neural_network(model_type=args.model, seed=args.seed, tag=args.tag, save_model=args.save_model)