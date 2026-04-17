import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from preprocessing import preprocess, FEATURE_COLUMNS


def train_model(X_train, y_train) -> RandomForestClassifier:
   
    print("Training Random Forest...")

    clf = RandomForestClassifier(
        n_estimators=150,       # 150 trees — good balance of performance vs speed
        max_depth=12,           # prevent overfitting on small datasets
        min_samples_split=10,   # another anti-overfitting measure
        class_weight="balanced",# compensate for the fraud/legit imbalance
        random_state=42,
        n_jobs=-1               # use all CPU cores
    )

    clf.fit(X_train, y_train)
    print("Training done.")
    return clf


def evaluate_model(clf, X_test, y_test, output_dir: str = "outputs"):
    
    os.makedirs(output_dir, exist_ok=True)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]  # probability of fraud

    print("\n=== Model Evaluation ===")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_test, y_proba):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    # Save confusion matrix plot
    _plot_confusion_matrix(y_test, y_pred, output_dir)

    # Save feature importance plot
    _plot_feature_importance(clf, output_dir)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def _plot_confusion_matrix(y_test, y_pred, output_dir: str):
    """Save a heatmap of the confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legit", "Fraud"],
        yticklabels=["Legit", "Fraud"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()

    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {path}")


def _plot_feature_importance(clf, output_dir: str):
    """Bar chart of which features the model found most useful."""
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [FEATURE_COLUMNS[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(sorted_features[::-1], sorted_importances[::-1], color="steelblue")
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importances (Random Forest)")
    plt.tight_layout()

    path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Feature importance chart saved → {path}")


def save_model(clf, path: str = "models/fraud_model.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(clf, path)
    print(f"Model saved → {path}")


if __name__ == "__main__":
    # Generate data first if it doesn't exist
    if not os.path.exists("data/transactions.csv"):
        print("Dataset not found. Generating it first...")
        from generate_dataset import generate_transactions
        df = generate_transactions(10_000)
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/transactions.csv", index=False)
        print(f"Dataset generated: {len(df)} rows\n")

    # Preprocess
    X_train, X_test, y_train, y_test, _ = preprocess(
        filepath="data/transactions.csv",
        save_scaler_path="models/scaler.pkl"
    )

    # Train
    model = train_model(X_train, y_train)

    # Evaluate
    metrics = evaluate_model(model, X_test, y_test, output_dir="outputs")

    # Save
    save_model(model, path="models/fraud_model.pkl")

    print("\nAll done. Model and plots are saved.")
