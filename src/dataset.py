from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
SEED = 42
TEST_SIZE = 0.20
VALIDATION_SHARE_OF_TRAIN_VAL = 0.20
FAILURE_MULTIPLIER = 3

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"


@dataclass
class PreparedData:
    X_train_tensor: torch.Tensor
    Y_train_tensor: torch.Tensor
    X_val_tensor: torch.Tensor
    Y_val_tensor: torch.Tensor
    X_test_tensor: torch.Tensor
    Y_test_tensor: torch.Tensor
    scaler: StandardScaler
    train_original_counts: dict
    train_smote_counts: dict
    validation_counts: dict
    test_counts: dict
    train_source_indices: set
    validation_source_indices: set
    test_source_indices: set


def class_counts(labels):
    return pd.Series(labels).value_counts().sort_index().astype(int).to_dict()


def prepare_data() -> PreparedData:
    """Split original rows first and apply SMOTE only to the training partition."""
    df = pd.read_csv(DATA_PATH)

    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df[TARGET],
    )
    train_df, validation_df = train_test_split(
        train_val_df,
        test_size=VALIDATION_SHARE_OF_TRAIN_VAL,
        random_state=SEED,
        stratify=train_val_df[TARGET],
    )

    train_indices = set(train_df.index)
    validation_indices = set(validation_df.index)
    test_indices = set(test_df.index)
    assert train_indices.isdisjoint(validation_indices)
    assert train_indices.isdisjoint(test_indices)
    assert validation_indices.isdisjoint(test_indices)
    assert len(train_indices | validation_indices | test_indices) == len(df)

    X_train_original = train_df[FEATURES]
    Y_train_original = train_df[TARGET]
    X_validation = validation_df[FEATURES]
    Y_validation = validation_df[TARGET]
    X_test = test_df[FEATURES]
    Y_test = test_df[TARGET]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_original)
    X_validation_scaled = scaler.transform(X_validation)
    X_test_scaled = scaler.transform(X_test)

    original_failure_count = int((Y_train_original == 1).sum())
    target_failure_count = original_failure_count * FAILURE_MULTIPLIER
    smote = SMOTE(
        sampling_strategy={1: target_failure_count},
        random_state=SEED,
        k_neighbors=5,
    )
    X_train_smote, Y_train_smote = smote.fit_resample(
        X_train_scaled,
        Y_train_original,
    )

    original_counts = class_counts(Y_train_original)
    smote_counts = class_counts(Y_train_smote)
    assert smote_counts[0] == original_counts[0]
    assert smote_counts[1] == original_counts[1] * FAILURE_MULTIPLIER

    return PreparedData(
        X_train_tensor=torch.tensor(X_train_smote, dtype=torch.float32),
        Y_train_tensor=torch.tensor(Y_train_smote.to_numpy(), dtype=torch.long),
        X_val_tensor=torch.tensor(X_validation_scaled, dtype=torch.float32),
        Y_val_tensor=torch.tensor(Y_validation.to_numpy(), dtype=torch.long),
        X_test_tensor=torch.tensor(X_test_scaled, dtype=torch.float32),
        Y_test_tensor=torch.tensor(Y_test.to_numpy(), dtype=torch.long),
        scaler=scaler,
        train_original_counts=original_counts,
        train_smote_counts=smote_counts,
        validation_counts=class_counts(Y_validation),
        test_counts=class_counts(Y_test),
        train_source_indices=train_indices,
        validation_source_indices=validation_indices,
        test_source_indices=test_indices,
    )


def print_data_summary(data: PreparedData) -> None:
    print("Original training class counts:", data.train_original_counts)
    print("Training class counts after SMOTE:", data.train_smote_counts)
    print("Validation class counts (unchanged):", data.validation_counts)
    print("Test class counts (unchanged):", data.test_counts)
    print("Training tensor rows after SMOTE:", len(data.Y_train_tensor))
    print("Validation rows:", len(data.Y_val_tensor))
    print("Test rows:", len(data.Y_test_tensor))


if __name__ == "__main__":
    print_data_summary(prepare_data())
