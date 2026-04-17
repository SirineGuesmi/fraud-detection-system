import argparse
import os
import joblib
import numpy as np
import pandas as pd

from preprocessing import FEATURE_COLUMNS


MODEL_PATH = "models/fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"

# Fraud threshold: 0.4 (more cautious, more fraud detected, more false positives) 
FRAUD_THRESHOLD = 0.40


def load_artifacts():
    """Load model and scaler from disk. Raise a clear error if missing."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            "Model or scaler not found.\n"
            "Please run 'python train.py' first."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict_one(transaction: dict, model, scaler) -> dict:
   """Predict fraud (1 transaction) → proba, flag, risk"""
# 1-row DataFrame (2D required)
    df = pd.DataFrame([transaction], columns=FEATURE_COLUMNS)

    df_scaled_arr = scaler.transform(df)
    df_scaled = pd.DataFrame(df_scaled_arr, columns=FEATURE_COLUMNS)
    proba = model.predict_proba(df_scaled)[0][1]  # P(fraud)
    is_fraud = int(proba >= FRAUD_THRESHOLD)

    # Simple risk bucketing for human-readable output
    if proba < 0.2:
        risk = "LOW"
    elif proba < 0.5:
        risk = "MEDIUM"
    elif proba < 0.75:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    return {
        "fraud_probability": round(float(proba), 4),
        "is_fraud": is_fraud,
        "risk_level": risk,
    }


def predict_batch(filepath: str, model, scaler) -> pd.DataFrame:
    """Score CSV → add predictions (needs FEATURE_COLUMNS; extra cols kept)"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(filepath)

    # Check that required columns are present
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing columns: {missing_cols}")

    # Handle any missing values with column medians (same strategy as training)
    for col in FEATURE_COLUMNS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    X = df[FEATURE_COLUMNS]
    X_scaled = scaler.transform(X)

    probas = model.predict_proba(X_scaled)[:, 1]
    preds = (probas >= FRAUD_THRESHOLD).astype(int)

    df["fraud_probability"] = probas.round(4)
    df["predicted_fraud"] = preds
    df["risk_level"] = pd.cut(
        probas,
        bins=[-0.001, 0.2, 0.5, 0.75, 1.001],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    )

    return df


def demo_single_prediction(model, scaler):
    """Run a couple of example transactions to show the system working."""

    print("\n=== Single Transaction Predictions ===\n")

    examples = [
        {
            "name": "Normal grocery purchase",
            "data": {
                "amount": 45.50,
                "hour_of_day": 14,
                "distance_from_home": 3.2,
                "distance_from_last_transaction": 1.1,
                "ratio_to_median_amount": 0.9,
                "online_order": 0,
                "used_pin": 1,
                "used_chip": 1,
            }
        },
        {
            "name": "Suspicious late-night online purchase",
            "data": {
                "amount": 890.00,
                "hour_of_day": 3,
                "distance_from_home": 450.0,
                "distance_from_last_transaction": 380.0,
                "ratio_to_median_amount": 4.2,
                "online_order": 1,
                "used_pin": 0,
                "used_chip": 0,
            }
        },
        {
            "name": "Medium-risk borderline transaction",
            "data": {
                "amount": 210.00,
                "hour_of_day": 22,
                "distance_from_home": 85.0,
                "distance_from_last_transaction": 60.0,
                "ratio_to_median_amount": 2.1,
                "online_order": 1,
                "used_pin": 0,
                "used_chip": 1,
            }
        },
    ]

    for ex in examples:
        result = predict_one(ex["data"], model, scaler)
        print(f"  Transaction: {ex['name']}")
        print(f"  Amount: ${ex['data']['amount']:.2f} | Hour: {ex['data']['hour_of_day']:02d}:00")
        print(f"  → Fraud probability : {result['fraud_probability']:.2%}")
        print(f"  → Risk level        : {result['risk_level']}")
        print(f"  → Flagged as fraud  : {'YES ⚠️' if result['is_fraud'] else 'NO ✓'}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Fraud Detection Predictor")
    parser.add_argument("--single", action="store_true",
                        help="Run demo single-transaction predictions")
    parser.add_argument("--batch", type=str, default=None,
                        help="Path to CSV file for batch prediction")
    args = parser.parse_args()

    model, scaler = load_artifacts()

    if args.batch:
        print(f"\nRunning batch prediction on: {args.batch}")
        results = predict_batch(args.batch, model, scaler)
        out_path = "outputs/batch_predictions.csv"
        os.makedirs("outputs", exist_ok=True)
        results.to_csv(out_path, index=False)
        print(f"Results saved → {out_path}")
        flagged = results["predicted_fraud"].sum()
        print(f"Flagged {flagged} / {len(results)} transactions as fraud.")
    else:
        # Default: run demo predictions
        demo_single_prediction(model, scaler)


if __name__ == "__main__":
    main()
