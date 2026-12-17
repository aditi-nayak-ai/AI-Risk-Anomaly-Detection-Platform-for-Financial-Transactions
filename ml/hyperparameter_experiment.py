
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "hyperparameter_results.csv"

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_FEATURES + ["Amount_log", "Time"]


# Previously completed configurations.
# These results are recorded rather than recalculated.
PREVIOUS_RESULTS = [
    {
        "n_estimators": 100,
        "max_samples": "auto",
        "max_features": 1.0,
        "pr_auc": 0.023401,
        "roc_auc": 0.929803,
        "precision": 0.032342,
        "recall": 0.480769,
        "f1": 0.060606,
        "tp": 25,
        "fp": 748,
        "fn": 27,
        "flagged": 773,
        "status": "completed",
    },
    {
        "n_estimators": 200,
        "max_samples": "auto",
        "max_features": 1.0,
        "pr_auc": 0.026129,
        "roc_auc": 0.933461,
        "precision": 0.040541,
        "recall": 0.346154,
        "f1": 0.072581,
        "tp": 18,
        "fp": 426,
        "fn": 34,
        "flagged": 444,
        "status": "completed",
    },
    {
        "n_estimators": 300,
        "max_samples": "auto",
        "max_features": 1.0,
        "pr_auc": 0.030705,
        "roc_auc": 0.938045,
        "precision": 0.050992,
        "recall": 0.346154,
        "f1": 0.088889,
        "tp": 18,
        "fp": 335,
        "fn": 34,
        "flagged": 353,
        "status": "completed",
    },
    {
        "n_estimators": 500,
        "max_samples": "auto",
        "max_features": 1.0,
        "pr_auc": 0.029844,
        "roc_auc": 0.940392,
        "precision": 0.051351,
        "recall": 0.365385,
        "f1": 0.090047,
        "tp": 19,
        "fp": 351,
        "fn": 33,
        "flagged": 370,
        "status": "completed",
    },
    {
        "n_estimators": 300,
        "max_samples": 0.5,
        "max_features": 1.0,
        "pr_auc": 0.051956,
        "roc_auc": 0.944237,
        "precision": 0.089701,
        "recall": 0.519231,
        "f1": 0.152975,
        "tp": 27,
        "fp": 274,
        "fn": 25,
        "flagged": 301,
        "status": "completed",
    },
]


def load_data():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    df = pd.read_csv(TRAIN_PATH)

    required = set(PCA_FEATURES + ["Amount", "Time", "Class"])
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Training dataset cannot be empty.")

    if not df["Time"].is_monotonic_increasing:
        raise ValueError("Training data is not chronological.")

    split_index = int(len(df) * 0.8)

    fitting = df.iloc[:split_index].copy()
    validation = df.iloc[split_index:].copy()

    if fitting["Time"].max() >= validation["Time"].min():
        raise ValueError("Fitting and validation periods overlap.")

    return fitting, validation


def prepare_features(df):
    X = df[PCA_FEATURES].copy()

    X["Amount_log"] = np.log1p(df["Amount"])
    X["Time"] = df["Time"]

    if X.isnull().any().any():
        raise ValueError("Missing feature values detected.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values detected.")

    return X


def evaluate_model(fitting, validation, max_features):
    X_fit = prepare_features(fitting)
    X_val = prepare_features(validation)

    y_val = validation["Class"].to_numpy()

    model = IsolationForest(
        n_estimators=300,
        max_samples=0.5,
        max_features=max_features,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_fit)

    scores = -model.score_samples(X_val)

    precision_curve, recall_curve, thresholds = (
        precision_recall_curve(y_val, scores)
    )

    f1_scores = (
        2 * precision_curve[:-1] * recall_curve[:-1]
        / (
            precision_curve[:-1]
            + recall_curve[:-1]
            + 1e-12
        )
    )

    best_index = int(np.argmax(f1_scores))
    threshold = float(thresholds[best_index])

    predictions = (scores >= threshold).astype(int)

    tp = int(((predictions == 1) & (y_val == 1)).sum())
    fp = int(((predictions == 1) & (y_val == 0)).sum())
    fn = int(((predictions == 0) & (y_val == 1)).sum())

    return {
        "n_estimators": 300,
        "max_samples": 0.5,
        "max_features": max_features,
        "pr_auc": average_precision_score(y_val, scores),
        "roc_auc": roc_auc_score(y_val, scores),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": float(f1_scores[best_index]),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "flagged": int(predictions.sum()),
        "status": "completed",
    }


def save_results(results):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        RESULTS_PATH,
        index=False,
    )

    print(f"\nResults saved to: {RESULTS_PATH}", flush=True)


def main():
    fitting, validation = load_data()

    print("ISOLATION FOREST HYPERPARAMETER EXPERIMENT")
    print(f"Fitting records: {len(fitting)}")
    print(f"Validation records: {len(validation)}")
    print(f"Validation fraud cases: {int(validation['Class'].sum())}")
    print(f"Features: {len(FEATURES)}")

    results = PREVIOUS_RESULTS.copy()

    save_results(results)

    # Only one new configuration.
    configurations = [0.75]

    for index, max_features in enumerate(configurations, start=1):
        print(
            f"\nNew configuration {index}/{len(configurations)}",
            flush=True,
        )

        print(
            "Trees=300, Max samples=0.5, "
            f"Max features={max_features}",
            flush=True,
        )

        result = evaluate_model(
            fitting,
            validation,
            max_features=max_features,
        )

        results.append(result)
        save_results(results)

        print(f"PR-AUC: {result['pr_auc']:.6f}")
        print(f"ROC-AUC: {result['roc_auc']:.6f}")
        print(f"Precision: {result['precision']:.4%}")
        print(f"Recall: {result['recall']:.4%}")
        print(f"F1: {result['f1']:.6f}")
        print(f"True positives: {result['tp']}")
        print(f"False positives: {result['fp']}")
        print(f"Missed fraud: {result['fn']}")
        print(f"Total flagged: {result['flagged']}")

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        by=["pr_auc", "f1"],
        ascending=False,
    )

    print("\nFINAL HYPERPARAMETER COMPARISON")

    print(
        summary[
            [
                "n_estimators",
                "max_samples",
                "max_features",
                "pr_auc",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "tp",
                "fp",
                "fn",
                "flagged",
            ]
        ].to_string(index=False)
    )

    print("\nExperiment completed.")
    print("No model was saved.")
    print("Final test dataset was not used.")


if __name__ == "__main__":
    main()
