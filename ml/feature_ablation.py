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

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]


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

    if df.empty or not df["Time"].is_monotonic_increasing:
        raise ValueError("Training data is empty or not chronological.")

    split_index = int(len(df) * 0.8)

    fitting = df.iloc[:split_index].copy()
    validation = df.iloc[split_index:].copy()

    if fitting["Time"].max() >= validation["Time"].min():
        raise ValueError("Fitting and validation periods overlap.")

    return fitting, validation


def prepare_features(df, feature_set):
    X = pd.DataFrame(index=df.index)

    for feature in feature_set:
        if feature == "Amount_log":
            X["Amount_log"] = np.log1p(df["Amount"])
        else:
            X[feature] = df[feature]

    if X.isnull().any().any():
        raise ValueError("Feature data contains missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature data contains non-finite values.")

    return X


def evaluate_feature_set(name, fitting, validation, features):
    X_fit = prepare_features(fitting, features)
    X_val = prepare_features(validation, features)

    y_val = validation["Class"].to_numpy()

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_fit)

    # Higher score means more anomalous.
    scores = -model.score_samples(X_val)

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        scores,
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_scores))
    threshold = float(thresholds[best_index])

    predictions = (scores >= threshold).astype(int)

    tp = int(((predictions == 1) & (y_val == 1)).sum())
    fp = int(((predictions == 1) & (y_val == 0)).sum())
    fn = int(((predictions == 0) & (y_val == 1)).sum())

    return {
        "name": name,
        "features": len(features),
        "pr_auc": average_precision_score(y_val, scores),
        "roc_auc": roc_auc_score(y_val, scores),
        "threshold": threshold,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1_scores[best_index],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "flagged": int(predictions.sum()),
    }


def main():
    fitting, validation = load_data()

    print("CHRONOLOGICAL FEATURE ABLATION")
    print(f"Fitting records: {len(fitting)}")
    print(f"Validation records: {len(validation)}")
    print(f"Validation fraud cases: {int(validation['Class'].sum())}")

    feature_sets = [
        ("PCA only", PCA_FEATURES),

        ("PCA + raw Amount", PCA_FEATURES + ["Amount"]),

        ("PCA + log Amount", PCA_FEATURES + ["Amount_log"]),

        (
            "PCA + log Amount + Time",
            PCA_FEATURES + ["Amount_log", "Time"],
        ),

        (
            "PCA + raw Amount + Time",
            PCA_FEATURES + ["Amount", "Time"],
        ),
    ]

    results = []

    for name, features in feature_sets:
        print(f"\nEvaluating: {name}", flush=True)

        result = evaluate_feature_set(
            name,
            fitting,
            validation,
            features,
        )

        results.append(result)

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

    print("\n\nFEATURE ABLATION SUMMARY")
    print(
        summary[
            [
                "name",
                "features",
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
        ].to_string(
            index=False,
            formatters={
                "pr_auc": "{:.6f}".format,
                "roc_auc": "{:.6f}".format,
                "precision": "{:.4%}".format,
                "recall": "{:.4%}".format,
                "f1": "{:.6f}".format,
            },
        )
    )

    print("\nExperiment completed.")
    print("No model was saved.")
    print("Final test dataset was not used.")


if __name__ == "__main__":
    main()