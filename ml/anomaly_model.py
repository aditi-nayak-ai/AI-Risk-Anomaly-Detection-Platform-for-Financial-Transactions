
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.utils.validation import check_is_fitted


class AnomalyDetector:
    def __init__(self):
        self.model = IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=42,
            n_jobs=-1,
        )
        self.is_trained = False
        self.feature_names = None
        self.anomaly_threshold = None

    def train(self, X: pd.DataFrame):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Training input must be a pandas DataFrame.")

        if X.empty:
            raise ValueError("Training dataset cannot be empty.")

        if len(X) < 20:
            raise ValueError("At least 20 records are required for training.")

        if X.isnull().any().any():
            raise ValueError("Training data contains missing values.")

        values = X.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Training data must contain finite values.")

        self.feature_names = list(X.columns)
        self.model.fit(X)
        self.anomaly_threshold = None
        self.is_trained = True

        return self

    def set_anomaly_threshold(self, threshold):
        if not self.is_trained:
            raise RuntimeError(
                "Cannot set a threshold on an untrained model."
            )

        if isinstance(threshold, (bool, np.bool_)):
            raise ValueError("Anomaly threshold must be a finite number.")

        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Anomaly threshold must be a finite number."
            ) from exc

        if not np.isfinite(threshold):
            raise ValueError("Anomaly threshold must be finite.")

        self.anomaly_threshold = threshold
        return self

    def predict(self, X: pd.DataFrame):
        if not self.is_trained:
            raise RuntimeError(
                "Model is not trained. Load a trained model or train first."
            )

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Prediction input must be a pandas DataFrame.")

        if list(X.columns) != self.feature_names:
            raise ValueError(
                "Prediction feature columns do not match training."
            )

        if X.empty or X.isnull().any().any():
            raise ValueError(
                "Prediction data is empty or contains missing values."
            )

        values = X.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "Prediction data must contain finite values."
            )

        scores = self.model.decision_function(X)

        if self.anomaly_threshold is None:
            predictions = self.model.predict(X)
        else:
            anomaly_scores = -scores
            predictions = np.where(
                anomaly_scores >= self.anomaly_threshold,
                -1,
                1,
            )

        return scores, predictions

    def explain(self, X: pd.DataFrame):
        if not self.is_trained:
            raise RuntimeError(
                "Cannot explain predictions with an untrained model."
            )

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Explanation input must be a pandas DataFrame.")

        if list(X.columns) != self.feature_names:
            raise ValueError(
                "Explanation feature columns do not match training."
            )

        if X.empty or X.isnull().any().any():
            raise ValueError(
                "Explanation data is empty or contains missing values."
            )

        values = X.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "Explanation data must contain finite values."
            )

        try:
            import shap
        except ImportError as exc:
            raise RuntimeError(
                "SHAP is required for model explanations."
            ) from exc

        explainer = shap.TreeExplainer(self.model)
        return explainer.shap_values(X)

    def save(self, path="ml/model.joblib"):
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model.")

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        artifact = {
            "model": self.model,
            "feature_names": self.feature_names,
            "anomaly_threshold": self.anomaly_threshold,
        }

        joblib.dump(artifact, destination)

    def load(self, path="ml/model.joblib"):
        source = Path(path)

        if not source.exists() or source.stat().st_size == 0:
            raise FileNotFoundError(
                f"Model artifact not found or empty: {source}"
            )

        artifact = joblib.load(source)

        if not isinstance(artifact, dict):
            raise ValueError("Invalid model artifact format.")

        if "model" not in artifact or "feature_names" not in artifact:
            raise ValueError("Model artifact is missing required fields.")

        feature_names = artifact["feature_names"]

        if (
            not isinstance(feature_names, list)
            or not feature_names
            or not all(isinstance(name, str) for name in feature_names)
        ):
            raise ValueError("Invalid model feature names.")

        threshold = artifact.get("anomaly_threshold")

        if threshold is not None:
            if isinstance(threshold, (bool, np.bool_)):
                raise ValueError("Invalid anomaly threshold in model artifact.")

            try:
                threshold = float(threshold)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Invalid anomaly threshold in model artifact."
                ) from exc

            if not np.isfinite(threshold):
                raise ValueError(
                    "Invalid anomaly threshold in model artifact."
                )

        check_is_fitted(artifact["model"])

        self.model = artifact["model"]
        self.feature_names = feature_names
        self.anomaly_threshold = threshold
        self.is_trained = True

        return self
