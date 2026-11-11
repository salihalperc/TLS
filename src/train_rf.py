"""
Random Forest baseline training script for CESNET-TLS22 project.
Performs grid search on validation set, trains final model,
saves predictions, metrics, and feature importances figure.
"""

import os
import time
import json
import yaml
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from plots import plot_rf_feature_importances


def train_random_forest(config_path: str = "config.yaml") -> None:
    """
    Executes Random Forest grid search, final training, and evaluation according to Section 6.1.
    Optimized for RAM efficiency.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = config["seed"]
    rf_cfg = config["rf"]
    processed_dir = config["preprocessing"]["processed_dir"]
    pred_dir = "results/predictions"
    fig_dir = "results/figures"

    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("Loading preprocessed flow data...")
    train_data = np.load(os.path.join(processed_dir, "train_data.npz"))
    val_data = np.load(os.path.join(processed_dir, "val_data.npz"))
    test_data = np.load(os.path.join(processed_dir, "test_data.npz"))

    # float32 tipinde tutarak bellek tasarrufu sağlıyoruz
    X_train, y_train = train_data["X_flow"].astype(np.float32), train_data["y"]
    X_val, y_val = val_data["X_flow"].astype(np.float32), val_data["y"]
    X_test, y_test = test_data["X_flow"].astype(np.float32), test_data["y"]

    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}, Test shape: {X_test.shape}")

    # ---------------------------------------------------------
    # Grid Search on Validation Set
    # ---------------------------------------------------------
    best_val_f1 = -1.0
    best_params = {}

    max_depth_grid = rf_cfg["max_depth_grid"]
    min_samples_leaf_grid = rf_cfg["min_samples_leaf_grid"]

    print("\n--- Starting Grid Search on Validation Set ---")
    for max_depth in max_depth_grid:
        for min_samples_leaf in min_samples_leaf_grid:
            rf = RandomForestClassifier(
                n_estimators=rf_cfg["n_estimators"],
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                class_weight="balanced_subsample",
                n_jobs=4,  # İşlemci/RAM aşırı yüklenmesini önlemek için 4 iş parçacığı
                random_state=seed
            )
            rf.fit(X_train, y_train)
            val_preds = rf.predict(X_val)
            val_f1 = f1_score(y_val, val_preds, average="macro")

            print(f"Params: max_depth={max_depth}, min_samples_leaf={min_samples_leaf} | Val Macro-F1: {val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_params = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf}

    print(f"\nBest Grid Search Params: {best_params} with Val Macro-F1: {best_val_f1:.4f}")

    # ---------------------------------------------------------
    # Final Model Training & Timing
    # ---------------------------------------------------------
    print("\nTraining final Random Forest model with best parameters...")
    final_rf = RandomForestClassifier(
        n_estimators=rf_cfg["n_estimators"],
        max_depth=best_params["max_depth"],
        min_samples_leaf=best_params["min_samples_leaf"],
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=seed
    )

    t_start = time.time()
    final_rf.fit(X_train, y_train)
    train_time = time.time() - t_start

    # Validation Predictions & Metrics
    val_preds = final_rf.predict(X_val)
    val_proba = final_rf.predict_proba(X_val).astype(np.float32)
    val_macro_f1 = f1_score(y_val, val_preds, average="macro")
    val_acc = accuracy_score(y_val, val_preds)

    # Inference Timing on 1,000 flows
    sample_1k = X_test[:1000]
    t_inf_start = time.time()
    _ = final_rf.predict(sample_1k)
    inference_time_1k = time.time() - t_inf_start

    # Test Predictions & Metrics
    test_preds = final_rf.predict(X_test)
    test_proba = final_rf.predict_proba(X_test).astype(np.float32)
    test_macro_f1 = f1_score(y_test, test_preds, average="macro")
    test_acc = accuracy_score(y_test, test_preds)
    test_weighted_f1 = f1_score(y_test, test_preds, average="weighted")

    print("\n--- Random Forest Final Results ---")
    print(f"Training Time: {train_time:.2f}s")
    print(f"Inference Time per 1,000 flows: {inference_time_1k * 1000:.2f}ms")
    print(f"Validation Macro-F1: {val_macro_f1:.4f}")
    print(f"Test Macro-F1: {test_macro_f1:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Weighted-F1: {test_weighted_f1:.4f}")

    # Save Predictions & Metrics
    np.savez_compressed(
        os.path.join(pred_dir, "rf_preds.npz"),
        y_val_true=y_val, y_val_pred=val_preds, y_val_proba=val_proba,
        y_test_true=y_test, y_test_pred=test_preds, y_test_proba=test_proba
    )

    depths = [estimator.tree_.max_depth for estimator in final_rf.estimators_]
    avg_depth = float(np.mean(depths))

    rf_metrics = {
        "model_name": "Random Forest",
        "best_params": best_params,
        "n_estimators": len(final_rf.estimators_),
        "avg_tree_depth": avg_depth,
        "train_time_sec": train_time,
        "inference_time_1k_sec": inference_time_1k,
        "val_macro_f1": float(val_macro_f1),
        "val_accuracy": float(val_acc),
        "test_macro_f1": float(test_macro_f1),
        "test_accuracy": float(test_acc),
        "test_weighted_f1": float(test_weighted_f1)
    }

    with open(os.path.join(pred_dir, "rf_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rf_metrics, f, indent=2)

    # Feature Importances Plot
    feature_names = [
        "log_BYTES", "log_BYTES_REV", "log_PACKETS", "log_PACKETS_REV", "log_DURATION",
        "log_PPI_LEN", "log_PPI_DURATION", "log_PPI_ROUNDTRIPS", "log_bytes_per_pkt",
        "log_bytes_per_pkt_rev", "log_byte_ratio"
    ]
    if X_train.shape[1] > len(feature_names):
        feature_names += [f"FLAG_{i}" for i in range(X_train.shape[1] - len(feature_names))]

    plot_rf_feature_importances(
        importances=final_rf.feature_importances_,
        feature_names=feature_names,
        save_path=os.path.join(fig_dir, "rf_feature_importances.png"),
        top_n=15
    )


if __name__ == "__main__":
    train_random_forest()