
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from ml.anomaly_model import AnomalyDetector
from ml.feature_engineering import FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_validation.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_test.csv"

MODEL_PATH = PROJECT_ROOT / "ml" / "model.joblib"

LABEL_COLUMN = "isFraud"
STEP_COLUMN = "step"


def load_dataset(path, name):
    if not path.exists():
        raise FileNotFoundError(
            f"{name} dataset not found: {path}. "
            "Run data/processed/prepare_paysim.py first."
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"{name} dataset cannot be empty.")

    required_columns = set(FEATURES) | {LABEL_COLUMN, STEP_COLUMN}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    return df


def validate_dataset(df, name):
    X = df[FEATURES].copy()

    if X.isnull().any().any():
        raise ValueError(f"{name} features contain missing values.")

    values = X.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"{name} features must contain finite values.")

    labels = pd.to_numeric(df[LABEL_COLUMN], errors="raise").to_numpy()

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{name} labels must contain only 0 and 1.")

    steps = pd.to_numeric(df[STEP_COLUMN], errors="raise").to_numpy()

    if not np.isfinite(steps).all():
        raise ValueError(f"{name} step values must be finite.")

    return X, labels.astype(int), steps


def train_model():
    train_df = load_dataset(TRAIN_PATH, "Training")
    validation_df = load_dataset(VALIDATION_PATH, "Validation")
    test_df = load_dataset(TEST_PATH, "Test")

    X_train, y_train, train_steps = validate_dataset(
        train_df, "Training"
    )
    X_validation, y_validation, validation_steps = validate_dataset(
        validation_df, "Validation"
    )
    X_test, y_test, test_steps = validate_dataset(
        test_df, "Test"
    )

    if len(X_train) < 20:
        raise ValueError("At least 20 training records are required.")

    if len(np.unique(y_validation)) != 2:
        raise ValueError(
            "Validation dataset must contain both fraud and non-fraud cases."
        )

    if len(np.unique(y_test)) != 2:
        raise ValueError(
            "Test dataset must contain both fraud and non-fraud cases."
        )

    if train_steps.max() >= validation_steps.min():
        raise ValueError(
            "Training and validation step ranges overlap."
        )

    if validation_steps.max() >= test_steps.min():
        raise ValueError(
            "Validation and test step ranges overlap."
        )

    print("Dataset validation completed.")
    print(f"Training records: {len(X_train):,}")
    print(f"Validation records: {len(X_validation):,}")
    print(f"Test records: {len(X_test):,}")
    print(f"Training fraud labels (not used for fitting): {y_train.sum():,}")
    print(f"Validation fraud cases: {y_validation.sum():,}")
    print(f"Test fraud cases: {y_test.sum():,}")
    print(f"Features: {FEATURES}")

    detector = AnomalyDetector()

    # Unsupervised fitting: labels are deliberately excluded.
    detector.train(X_train)

    # Select the classification threshold using validation labels only.
    validation_scores, _ = detector.predict(X_validation)
    validation_anomaly_scores = -validation_scores

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        validation_anomaly_scores,
    )

    if len(thresholds) == 0:
        raise ValueError("Unable to calculate validation thresholds.")

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])
    best_validation_f1 = float(f1_values[best_index])

    detector.set_anomaly_threshold(best_threshold)

    print("\nValidation threshold calibration")
    print(f"Selected anomaly threshold: {best_threshold:.10f}")
    print(f"Validation precision: {precision[best_index]:.6f}")
    print(f"Validation recall: {recall[best_index]:.6f}")
    print(f"Validation F1: {best_validation_f1:.6f}")

    # Final evaluation: the test labels have not influenced training
    # or threshold selection.
    test_scores, test_predictions = detector.predict(X_test)
    test_anomaly_scores = -test_scores
    test_labels_predicted = (test_predictions == -1).astype(int)

    test_pr_auc = average_precision_score(
        y_test,
        test_anomaly_scores,
    )
    test_roc_auc = roc_auc_score(
        y_test,
        test_anomaly_scores,
    )

    test_precision = precision_score(
        y_test,
        test_labels_predicted,
        zero_division=0,
    )
    test_recall = recall_score(
        y_test,
        test_labels_predicted,
        zero_division=0,
    )
    test_f1 = f1_score(
        y_test,
        test_labels_predicted,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        test_labels_predicted,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    print("\nUntouched test-set evaluation")
    print(f"PR-AUC (Average Precision): {test_pr_auc:.6f}")
    print(f"ROC-AUC: {test_roc_auc:.6f}")
    print(f"Precision: {test_precision:.6f}")
    print(f"Recall: {test_recall:.6f}")
    print(f"F1-score: {test_f1:.6f}")

    print("\nConfusion matrix")
    print(f"True negatives: {tn:,}")
    print(f"False positives: {fp:,}")
    print(f"False negatives: {fn:,}")
    print(f"True positives: {tp:,}")

    detector.save(str(MODEL_PATH))

    print("\nModel training completed successfully.")
    print(f"Calibrated threshold: {detector.anomaly_threshold:.10f}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
