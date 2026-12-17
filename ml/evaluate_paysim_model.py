
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ml.anomaly_model import AnomalyDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_processed.csv"
MODEL_PATH = PROJECT_ROOT / "ml" / "paysim_model.joblib"

FEATURES = ["amount_log", "transaction_hour"]
TARGET = "isFraud"


def evaluate_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    detector = AnomalyDetector()
    detector.load(str(MODEL_PATH))

    scores, predictions = detector.predict(X_test)

    y_pred = (predictions == -1).astype(int)
    anomaly_scores = -scores

    print("\nPAYSim MODEL EVALUATION")
    print("=" * 55)

    print(f"Test records: {len(X_test):,}")
    print(f"Actual fraud cases: {int(y_test.sum())}")

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Normal", "Fraud"],
            zero_division=0,
        )
    )

    print("ROC-AUC:", roc_auc_score(y_test, anomaly_scores))
    print("PR-AUC:", average_precision_score(y_test, anomaly_scores))

    detected = int(((y_test == 1) & (y_pred == 1)).sum())
    false_positives = int(((y_test == 0) & (y_pred == 1)).sum())

    print("\nADDITIONAL METRICS")
    print(f"Frauds detected: {detected}")
    print(f"False positives: {false_positives}")


if __name__ == "__main__":
    evaluate_model()
