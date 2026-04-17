import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_amount",
    "online_order",
    "used_pin",
    "used_chip",
]

TARGET_COLUMN = "is_fraud"


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and do a quick sanity check."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Run generate_dataset.py first."
        )

    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} transactions.")
    print(f"Fraud rate: {df[TARGET_COLUMN].mean() * 100:.2f}%")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:

    missing_before = df[FEATURE_COLUMNS].isnull().sum().sum()

    for col in FEATURE_COLUMNS:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Filled '{col}' NaNs with median ({median_val:.2f})")

    missing_after = df[FEATURE_COLUMNS].isnull().sum().sum()
    print(f"Missing values: {missing_before} → {missing_after}")
    return df


def split_features_target(df: pd.DataFrame):
    """Separate X (features) and y (labels)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def scale_features(X_train, X_test, save_scaler_path: str = None):
   
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert back to DataFrames so column names are preserved
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=FEATURE_COLUMNS)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=FEATURE_COLUMNS)

    if save_scaler_path:
        os.makedirs(os.path.dirname(save_scaler_path), exist_ok=True)
        joblib.dump(scaler, save_scaler_path)
        print(f"Scaler saved to {save_scaler_path}")

    return X_train_scaled, X_test_scaled, scaler


def preprocess(filepath: str, test_size: float = 0.2, save_scaler_path: str = None):
   
    print("\n=== Data Preprocessing ===")

    df = load_data(filepath)

    print("\nHandling missing values...")
    df = handle_missing_values(df)

    X, y = split_features_target(df)

    # Stratify keeps the fraud ratio consistent in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Fraud in train: {y_train.sum()} | Fraud in test: {y_test.sum()}")

    print("\nScaling features...")
    X_train, X_test, scaler = scale_features(
        X_train, X_test,
        save_scaler_path=save_scaler_path
    )

    print("\nPreprocessing complete.\n")
    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    # Quick test run
    X_train, X_test, y_train, y_test, _ = preprocess(
        filepath="data/transactions.csv",
        save_scaler_path="models/scaler.pkl"
    )
    print("Sample X_train:\n", X_train.head(3))
