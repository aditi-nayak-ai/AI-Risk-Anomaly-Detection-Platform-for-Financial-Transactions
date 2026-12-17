
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"


def load_data():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Train/test datasets not found. Run split_dataset.py first."
        )

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    if "Class" not in train.columns or "Class" not in test.columns:
        raise ValueError("Class column is required for evaluation.")

    features = [column for column in train.columns if column != "Class"]

    if features != [column for column in test.columns if column != "Class"]:
        raise ValueError("Training and testing features do not match.")

    if not train["Time"].is_monotonic_increasing:
        raise ValueError("Training data is not chronologically sorted.")

    if not test["Time"].is_monotonic_increasing:
        raise ValueError("Testing data is not chronologically sorted.")

    return train, test, features


def validate_features(df, features, name):
    X = df[features]

    if X.isnull().any().any():
        raise ValueError(f"{name} contains missing feature values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains non-finite feature values.")

    return X


def main():
    print("Loading datasets...", flush=True)

    train, test, features = load_data()

    fit_index = int(len(train) * 0.8)

    fitting_data = train.iloc[:fit_index]
    validation_data = train.iloc[fit_index:]

    X_fit = validate_features(fitting_data, features, "Fitting data")
    X_val = validate_features(validation_data, features, "Validation data")
    X_test = validate_features(test, features, "Test data")

    y_val = validation_data["Class"].to_numpy()
    y_test = test["Class"].to_numpy()

    print("\nDataset sizes:")
    print(f"Fitting: {len(X_fit)}")
    print(f"Validation: {len(X_val)}")
    print(f"Testing: {len(X_test)}")

    print("\nTraining Isolation Forest...", flush=True)

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    # Class labels are deliberately excluded from model fitting.
    model.fit(X_fit)

    print("Model fitting completed.", flush=True)

    # Higher values represent more anomalous transactions.
    validation_scores = -model.score_samples(X_val)

    # Select the threshold using validation labels only.
    precision, recall, thresholds = precision_recall_curve(
        y_val,
        validation_scores,
    )

    if len(thresholds) == 0:
        raise RuntimeError("Unable to calculate a validation threshold.")

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_index])

    print("\nValidation results:")
    print(f"Fraud cases: {int(y_val.sum())}")
    print(f"Average Precision (PR-AUC): {average_precision_score(y_val, validation_scores):.6f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, validation_scores):.6f}")
    print(f"Selected threshold: {best_threshold:.8f}")
    print(f"Validation precision: {precision[best_index]:.6f}")
    print(f"Validation recall: {recall[best_index]:.6f}")
    print(f"Validation F1: {f1_scores[best_index]:.6f}")

    # The final test set is evaluated only after threshold selection.
    print("\nEvaluating untouched final test set...", flush=True)

    test_scores = -model.score_samples(X_test)
    test_predictions = (test_scores >= best_threshold).astype(int)

    print("\nFINAL TEST RESULTS")
    print(f"Test transactions: {len(y_test)}")
    print(f"Actual fraud cases: {int(y_test.sum())}")
    print(f"Predicted anomalies: {int(test_predictions.sum())}")

    print(
        f"Average Precision (PR-AUC): "
        f"{average_precision_score(y_test, test_scores):.6f}"
    )

    print(f"ROC-AUC: {roc_auc_score(y_test, test_scores):.6f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Genuine", "Fraud"],
            zero_division=0,
        )
    )

    print("Experiment completed. Model has not been saved.")


if __name__ == "__main__":
    main()
