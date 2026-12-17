
from pathlib import Path

import json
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

RESULTS_PATH = DATA_DIR / "selected_model_test_results.csv"
METADATA_PATH = DATA_DIR / "selected_model_evaluation_metadata.json"

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_FEATURES + ["Amount_log", "Time"]


def load_data():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training data not found: {TRAIN_PATH}")

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test data not found: {TEST_PATH}")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    required = set(PCA_FEATURES + ["Amount", "Time", "Class"])

    for name, df in [("Training", train), ("Test", test)]:
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} dataset missing columns: {sorted(missing)}"
            )

        if df.empty:
            raise ValueError(f"{name} dataset is empty.")

        if not df["Time"].is_monotonic_increasing:
            raise ValueError(f"{name} dataset is not chronological.")

    if train["Time"].max() >= test["Time"].min():
        raise ValueError("Training and test periods overlap.")

    return train, test


def prepare_features(df):
    X = df[PCA_FEATURES].copy()

    X["Amount_log"] = np.log1p(df["Amount"])
    X["Time"] = df["Time"]

    if X.isnull().any().any():
        raise ValueError("Feature data contains missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature data contains non-finite values.")

    return X[FEATURES]


def select_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores,
    )

    if len(thresholds) == 0:
        raise RuntimeError("Unable to calculate validation threshold.")

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1] + recall[:-1] + 1e-12
        )
    )

    best_index = int(np.argmax(f1_scores))

    return {
        "threshold": float(thresholds[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1_scores[best_index]),
    }


def main():
    print("SELECTED ISOLATION FOREST EVALUATION", flush=True)

    train, test = load_data()

    split_index = int(len(train) * 0.8)

    fitting = train.iloc[:split_index].copy()
    validation = train.iloc[split_index:].copy()

    print("\nDataset sizes:")
    print(f"Fitting: {len(fitting)}")
    print(f"Validation: {len(validation)}")
    print(f"Test: {len(test)}")

    print(f"\nFitting fraud cases: {int(fitting['Class'].sum())}")
    print(f"Validation fraud cases: {int(validation['Class'].sum())}")
    print(f"Test fraud cases: {int(test['Class'].sum())}")

    X_fit = prepare_features(fitting)
    X_val = prepare_features(validation)
    X_test = prepare_features(test)

    y_fit = fitting["Class"].to_numpy()
    y_val = validation["Class"].to_numpy()
    y_test = test["Class"].to_numpy()

    # Class labels are not used for fitting.
    model = IsolationForest(
        n_estimators=300,
        max_samples=0.5,
        max_features=1.0,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining selected model...", flush=True)
    model.fit(X_fit)

    print("Training completed.", flush=True)

    # Select operating threshold using validation labels only.
    validation_scores = -model.score_samples(X_val)

    threshold_result = select_threshold(
        y_val,
        validation_scores,
    )

    threshold = threshold_result["threshold"]

    print("\nVALIDATION RESULTS")
    print(f"PR-AUC: {average_precision_score(y_val, validation_scores):.6f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, validation_scores):.6f}")
    print(f"Threshold: {threshold:.8f}")
    print(f"Precision: {threshold_result['precision']:.4%}")
    print(f"Recall: {threshold_result['recall']:.4%}")
    print(f"F1: {threshold_result['f1']:.6f}")

    # Test labels are used only for reporting final metrics.
    print("\nEvaluating test dataset...", flush=True)

    test_scores = -model.score_samples(X_test)
    test_predictions = (test_scores >= threshold).astype(int)

    test_pr_auc = average_precision_score(y_test, test_scores)
    test_roc_auc = roc_auc_score(y_test, test_scores)

    matrix = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    report = classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Genuine", "Fraud"],
        output_dict=True,
        zero_division=0,
    )

    fraud_metrics = report["Fraud"]

    results = {
        "experiment": "selected_hyperparameter_post_hoc_evaluation",
        "n_estimators": 300,
        "max_samples": 0.5,
        "max_features": 1.0,
        "features": len(FEATURES),
        "threshold": threshold,
        "validation_pr_auc": average_precision_score(
            y_val, validation_scores
        ),
        "validation_roc_auc": roc_auc_score(
            y_val, validation_scores
        ),
        "validation_precision": threshold_result["precision"],
        "validation_recall": threshold_result["recall"],
        "validation_f1": threshold_result["f1"],
        "test_records": len(test),
        "test_fraud_cases": int(y_test.sum()),
        "test_pr_auc": test_pr_auc,
        "test_roc_auc": test_roc_auc,
        "test_precision": fraud_metrics["precision"],
        "test_recall": fraud_metrics["recall"],
        "test_f1": fraud_metrics["f1-score"],
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "predicted_anomalies": int(test_predictions.sum()),
        "evaluation_status": "post_hoc_test_evaluation",
    }

    pd.DataFrame([results]).to_csv(
        RESULTS_PATH,
        index=False,
    )

    metadata = {
        "experiment": "selected_hyperparameter_post_hoc_evaluation",
        "evaluation_status": "post_hoc_test_evaluation",
        "warning": (
            "The test dataset had been evaluated previously. "
            "These results must not be described as an untouched "
            "independent holdout evaluation."
        ),
        "features": FEATURES,
        "parameters": {
            "n_estimators": 300,
            "max_samples": 0.5,
            "max_features": 1.0,
            "contamination": "auto",
            "random_state": 42,
        },
        "threshold_selection": (
            "Maximum F1 on chronological validation partition."
        ),
        "threshold": threshold,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nSELECTED MODEL TEST RESULTS")
    print(f"PR-AUC: {test_pr_auc:.6f}")
    print(f"ROC-AUC: {test_roc_auc:.6f}")
    print(f"Precision: {fraud_metrics['precision']:.4%}")
    print(f"Recall: {fraud_metrics['recall']:.4%}")
    print(f"F1: {fraud_metrics['f1-score']:.6f}")

    print("\nConfusion Matrix:")
    print(matrix)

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

    print(f"\nResults saved: {RESULTS_PATH}")
    print(f"Metadata saved: {METADATA_PATH}")
    print("\nNo model artifact was saved.")
    print("Existing model.joblib was not modified.")
    print("Evaluation status: POST-HOC TEST EVALUATION.")


if __name__ == "__main__":
    main()
