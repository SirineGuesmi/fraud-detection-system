

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

np.random.seed(42)


def generate_transactions(n_samples=10_000):
    _, y = make_classification(
        n_samples=n_samples,
        n_features=9,
        n_informative=6,
        n_redundant=2,
        weights=[0.97, 0.03],   # ~3% fraud rate, realistic for credit cards
        flip_y=0.01,
        random_state=42
    )

    n_fraud = y.sum()
    n_legit = n_samples - n_fraud

    # --- Generate legit transactions ---
    legit = {
        "amount": np.random.exponential(scale=80, size=n_legit).clip(1, 5000),
        "hour_of_day": np.random.choice(range(24), size=n_legit,
                                         p=_daytime_distribution()),
        "day_of_week": np.random.randint(0, 7, size=n_legit),
        "distance_from_home": np.random.exponential(scale=15, size=n_legit).clip(0, 500),
        "distance_from_last_transaction": np.random.exponential(scale=5, size=n_legit).clip(0, 200),
        "ratio_to_median_amount": np.random.normal(loc=1.0, scale=0.3, size=n_legit).clip(0.1, 5),
        "online_order": np.random.choice([0, 1], size=n_legit, p=[0.65, 0.35]),
        "used_pin": np.random.choice([0, 1], size=n_legit, p=[0.2, 0.8]),
        "used_chip": np.random.choice([0, 1], size=n_legit, p=[0.1, 0.9]),
        "is_fraud": np.zeros(n_legit, dtype=int),
    }

    # --- Generate fraudulent transactions (different distribution) ---
    fraud = {
        "amount": np.random.exponential(scale=300, size=n_fraud).clip(50, 8000),
        "hour_of_day": np.random.choice(range(24), size=n_fraud,
                                          p=_nighttime_distribution()),
        "day_of_week": np.random.randint(0, 7, size=n_fraud),
        "distance_from_home": np.random.exponential(scale=120, size=n_fraud).clip(10, 2000),
        "distance_from_last_transaction": np.random.exponential(scale=80, size=n_fraud).clip(5, 3000),
        "ratio_to_median_amount": np.random.normal(loc=2.5, scale=0.8, size=n_fraud).clip(0.5, 10),
        "online_order": np.random.choice([0, 1], size=n_fraud, p=[0.25, 0.75]),
        "used_pin": np.random.choice([0, 1], size=n_fraud, p=[0.85, 0.15]),
        "used_chip": np.random.choice([0, 1], size=n_fraud, p=[0.8, 0.2]),
        "is_fraud": np.ones(n_fraud, dtype=int),
    }

    df_legit = pd.DataFrame(legit)
    df_fraud = pd.DataFrame(fraud)

    df = pd.concat([df_legit, df_fraud], ignore_index=True)

    # Shuffle so fraud isn't all at the bottom
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Inject a small amount of missing values (things happen in real data)
    for col in ["distance_from_home", "distance_from_last_transaction"]:
        missing_idx = df.sample(frac=0.015, random_state=7).index
        df.loc[missing_idx, col] = np.nan

    return df


def _daytime_distribution():
    """Legit transactions peak around shopping hours."""
    weights = np.ones(24)
    weights[9:21] *= 3.5   # 9am to 9pm: busier
    weights[0:5] *= 0.3    # late night: very quiet
    return weights / weights.sum()


def _nighttime_distribution():
    """Fraudulent transactions are more common at odd hours."""
    weights = np.ones(24)
    weights[1:5] *= 4.0    # 1am-5am: fraud hotspot
    weights[9:17] *= 0.6   # business hours: less fraud
    return weights / weights.sum()


if __name__ == "__main__":
    df = generate_transactions(n_samples=10_000)
    df.to_csv("data/transactions.csv", index=False)

    print(f"Dataset saved: {len(df)} rows")
    print(f"Fraud cases: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.1f}%)")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nMissing values:\n{df.isnull().sum()}")
