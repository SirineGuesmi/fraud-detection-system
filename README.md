# Banking Fraud Detection System

A machine learning project that detects fraudulent credit card transactions using a Random Forest classifier. Built as a portfolio project to demonstrate a practical end-to-end ML pipeline — from raw data to prediction.

---

## Project Idea

Credit card fraud is a real and costly problem. Banks process millions of transactions daily, and manually reviewing them isn't feasible. This project explores how machine learning can automate that process by learning the patterns that distinguish legitimate transactions from fraudulent ones.

The dataset here is synthetic (generated to mimic real-world distributions), since actual bank transaction data is confidential. The approach — and the code structure — mirrors what you'd find in a real production pipeline.

---

## Project Structure

```
fraud_detection/
│
├── data/
│   └── transactions.csv        # Generated dataset (created by generate_dataset.py)
│
├── models/
│   ├── fraud_model.pkl         # Saved trained model
│   └── scaler.pkl              # Saved feature scaler
│
├── outputs/
│   ├── confusion_matrix.png    # Evaluation plot
│   └── feature_importance.png  # Which features matter most
│
├── generate_dataset.py         # Synthetic dataset generation
├── preprocessing.py            # Data cleaning and preparation
├── train.py                    # Model training + evaluation
├── predict.py                  # Make predictions on new transactions
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate the dataset

```bash
python generate_dataset.py
```

This creates `data/transactions.csv` with 10,000 synthetic transactions (~3% fraud).

### 3. Train the model

```bash
python train.py
```

This will:
- Preprocess the data (handle missing values, scale features)
- Train a Random Forest classifier
- Print evaluation metrics (accuracy, precision, recall, F1, ROC-AUC)
- Save plots to `outputs/`
- Save the model to `models/`

### 4. Run predictions

**Demo mode (example transactions):**
```bash
python predict.py --single
```

**Batch mode (score a CSV file):**
```bash
python predict.py --batch data/transactions.csv
```

---

## Dataset Features

| Feature | Description |
|---|---|
| `amount` | Transaction amount in USD |
| `hour_of_day` | Hour the transaction occurred (0–23) |
| `distance_from_home` | Distance from cardholder's home (km) |
| `distance_from_last_transaction` | Distance from the previous transaction (km) |
| `ratio_to_median_amount` | How unusual the amount is vs. the card's history |
| `online_order` | 1 = e-commerce, 0 = in-person |
| `used_pin` | 1 = PIN was entered |
| `used_chip` | 1 = chip was used |
| `is_fraud` | Target label (1 = fraud) |

---

## Tools Used

- **Python 3.10+**
- **scikit-learn** — Random Forest, preprocessing, metrics
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Plots

---

## Model Choice: Why Random Forest?

I tried Logistic Regression first — it's simpler and trains faster, but it assumes a linear relationship between features and fraud probability, which isn't really the case here. Random Forest handles non-linear patterns naturally and also gives us feature importances, which makes the results easier to explain.

The `class_weight='balanced'` parameter is important: without it, the model would mostly just learn to always predict "not fraud" (and still get 97% accuracy, which is misleading and useless).

---

## Sample Results

```
Accuracy  : 0.9960
Precision : 0.9512
Recall    : 0.9375
F1 Score  : 0.9443
ROC-AUC   : 0.9981
```

*(Exact numbers will vary slightly depending on the random seed and generated data.)*

---

## Possible Improvements

- Try XGBoost or LightGBM for potentially better performance
- Add SHAP values for per-prediction explainability
- Build a simple Flask/FastAPI endpoint to serve predictions
- Use real anonymized data (e.g., the Kaggle Credit Card Fraud dataset)
- Add a hyperparameter tuning step with GridSearchCV

---

## Author

Built as a portfolio project. Feel free to use or adapt for your own learning.
