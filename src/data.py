"""
Data loading module for CESNET-TLS22 using cesnet-datazoo.
Returns train, validation, and test pandas DataFrames without performing feature engineering.
"""

from typing import Tuple
import pandas as pd
import yaml
from cesnet_datazoo.datasets import CESNET_TLS22
from cesnet_datazoo.config import DatasetConfig, AppSelection


def load_dataset(config_path: str = "config.yaml") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads CESNET-TLS22 dataset using configuration parameters.

    Args:
        config_path (str): Path to the config.yaml file.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (train_df, val_df, test_df)
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]

    # Map app selection string to AppSelection enum
    app_selection_map = {
        "ALL_KNOWN": AppSelection.ALL_KNOWN,
    }
    apps_sel = app_selection_map.get(data_cfg["apps_selection"], AppSelection.ALL_KNOWN)

    # Initialize dataset
    dataset = CESNET_TLS22(
        data_root=data_cfg["dataset_dir"],
        size=data_cfg["size"]
    )

    # Configure dataset split and selection
    ds_config = DatasetConfig(
        dataset=dataset,
        apps_selection=apps_sel,
        train_period_name=data_cfg["train_period_name"],
        test_period_name=data_cfg["test_period_name"]
    )
    dataset.set_dataset_config_and_initialize(ds_config)

    # Load splits
    train_df = dataset.get_train_df()
    val_df = dataset.get_val_df()
    test_df = dataset.get_test_df()

    return train_df, val_df, test_df


def print_dataset_summary(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """
    Prints summary statistics table for loaded train, validation, and test sets.

    Args:
        train_df (pd.DataFrame): Training dataframe.
        val_df (pd.DataFrame): Validation dataframe.
        test_df (pd.DataFrame): Test dataframe.
    """
    def get_num_categories(df: pd.DataFrame) -> int:
        if "CATEGORY" in df.columns:
            return df["CATEGORY"].nunique()
        elif "APP" in df.columns:
            return df["APP"].nunique()
        return 0

    summary_data = {
        "Split": ["Train (W-2021-40)", "Validation (W-2021-40)", "Test (W-2021-41)"],
        "Flow Count": [len(train_df), len(val_df), len(test_df)],
        "Unique Categories/Apps": [
            get_num_categories(train_df),
            get_num_categories(val_df),
            get_num_categories(test_df)
        ]
    }

    summary_df = pd.DataFrame(summary_data)
    print("\n--- Dataset Summary Table ---")
    print(summary_df.to_string(index=False))
    print("-----------------------------\n")


if __name__ == "__main__":
    train, val, test = load_dataset()
    print_dataset_summary(train, val, test)