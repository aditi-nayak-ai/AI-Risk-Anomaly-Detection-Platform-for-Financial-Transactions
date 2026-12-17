
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from ml.hyperparameter_experiment import (
    load_data,
    prepare_features,
)


N_ESTIMATORS = 300
MAX_SAMPLES = 0.5
MAX_FEATURES = 1.0
RANDOM_STATE = 42

RECALL_TARGETS = [0.50, 0.70, 0.80]


def main():
    fitting, validation = load_data()

    X_fit = prepare_features(fitting)
    X_val = prepare_features(validation)

    y_val = validation["Class"].to_numpy()

    fraud_count = int(y_val.sum())

    if fraud_count == 0:
        raise ValueError(
            "Validation dataset contains no fraud cases."
        )

    print("VALIDATION THRESHOLD ANALYSIS")
    print("-" * 55)

    print(f"Fitting records: {len(X_fit)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Validation fraud cases: {fraud_count}")
    print(f"Features: {X_fit.shape[1]}")

    print("\nUsing best tested configuration:")
    print(f"Trees: {N_ESTIMATORS}")
    print(f"Max samples: {MAX_SAMPLES}")
    print(f"Max features: {MAX_FEATURES}")

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples=MAX_SAMPLES,
        max_features=MAX_FEATURES,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nTraining model...", flush=True)

    model.fit(X_fit)

    scores = -model.score_samples(X_val)

    pr_auc = average_precision_score(
        y_val,
        scores,
    )

    roc_auc = roc_auc_score(
        y_val,
        scores,
    )

    precision, recall, thresholds = (
        precision_recall_curve(
            y_val,
            scores,
        )
    )

    print("\nVALIDATION MODEL PERFORMANCE")
    print(f"PR-AUC: {pr_auc:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")

    print("\nTHRESHOLD COMPARISON")
    print("=" * 55)

    for target_recall in RECALL_TARGETS:

        eligible = np.where(
            recall[:-1] >= target_recall
        )[0]

        if len(eligible) == 0:
            print(
                f"\nRecall target {target_recall:.0%}: "
                "unavailable"
            )
            continue

        best_index = eligible[
            np.argmax(precision[eligible])
        ]

        threshold = float(
            thresholds[best_index]
        )

        predictions = (
            scores >= threshold
        ).astype(int)

        tp = int(
            ((predictions == 1) & (y_val == 1)).sum()
        )

        fp = int(
            ((predictions == 1) & (y_val == 0)).sum()
        )

        fn = int(
            ((predictions == 0) & (y_val == 1)).sum()
        )

        tn = int(
            ((predictions == 0) & (y_val == 0)).sum()
        )

        actual_precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        actual_recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        f1 = (
            2 * actual_precision * actual_recall
            / (actual_precision + actual_recall)
            if actual_precision + actual_recall
            else 0.0
        )

        print(
            f"\nTarget recall: {target_recall:.0%}"
        )

        print(f"Threshold: {threshold:.8f}")
        print(f"Precision: {actual_precision:.4%}")
        print(f"Recall: {actual_recall:.4%}")
        print(f"F1-score: {f1:.6f}")

        print(f"True positives: {tp}")
        print(f"False positives: {fp}")
        print(f"True negatives: {tn}")
        print(f"Missed fraud: {fn}")

        print(
            f"Total flagged: {int(predictions.sum())}"
        )

    print("\nAnalysis completed.")
    print("No model was saved.")
    print("Final test dataset was not used.")


if __name__ == "__main__":
    main()
