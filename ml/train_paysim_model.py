
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ml.anomaly_model import AnomalyDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_processed.csv"
MODEL_PATH = PROJECT_ROOT / "ml" / "paysim_model.joblib"

FEATURES = ["amount_log", "transaction_hour"]
TARGET = "isFraud"

TEST_SIZE = 0.20
RANDOM_STATE = 42


def train_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)

    if not y.isin([0, 1]).all():
        raise ValueError("Fraud labels must contain only 0 and 1.")

    if y.nunique() != 2:
        raise ValueError("Both normal and fraud records are required.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Train exclusively on features. Fraud labels are never passed to the model.
    detector = AnomalyDetector()
    detector.train(X_train)

    # Lower decision_function scores indicate more anomalous records.
    decision_scores, predictions = detector.predict(X_test)
    anomaly_scores = -decision_scores

    roc_auc = roc_auc_score(y_test, anomaly_scores)
    pr_auc = average_precision_score(y_test, anomaly_scores)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    detector.save(MODEL_PATH)

    print("\nPaySim model training completed.")
    print("-" * 55)

    print(f"Total records:       {len(df):,}")
    print(f"Training records:    {len(X_train):,}")
    print(f"Testing records:     {len(X_test):,}")

    print(f"Training fraud labels (not used): {int(y_train.sum())}")
    print(f"Testing fraud cases:              {int(y_test.sum())}")

    print(f"\nFeatures: {FEATURES}")
    print(f"Model: Isolation Forest")
    print(f"Estimators: {detector.model.n_estimators}")
    print(f"Contamination: {detector.model.contamination}")

    print("\nExploratory evaluation:")
    print(f"ROC-AUC: {roc_auc:.6f}")
    print(f"PR-AUC:  {pr_auc:.6f}")

    print("\nIsolation Forest prediction distribution:")
    print(pd.Series(predictions).value_counts().to_string())

    print(f"\nSaved model: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
