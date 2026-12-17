
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from sqlalchemy.exc import IntegrityError

from db.database import SessionLocal
from db.models import Transaction as TransactionModel
from ml.anomaly_model import AnomalyDetector
from ml.feature_engineering import FEATURES, create_features


MODEL_PATH = Path(__file__).resolve().parents[1] / "ml" / "model.joblib"

model = AnomalyDetector()


def load_trained_model():
    """Load the trained model once and reuse it."""

    if model.is_trained:
        return model

    try:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {MODEL_PATH}"
            )

        model.load(str(MODEL_PATH))

        if not model.is_trained:
            raise RuntimeError("Model did not load successfully.")

        return model

    except Exception as exc:
        raise RuntimeError(
            "A valid trained model is required for predictions."
        ) from exc


def _duplicate_response(transaction):
    """Build a response for an already processed event."""

    return {
        "transaction_id": transaction.id,
        "event_id": transaction.event_id,
        "anomaly_score": float(transaction.risk_score),
        "risk_score": float(transaction.risk_score),
        "anomaly": bool(transaction.is_anomaly),
        "explanation": {},
        "explanation_status": "not_recomputed_duplicate",
        "duplicate": True,
    }


def predict_and_store(data):
    """Predict transaction anomalies and store results safely."""

    db = SessionLocal()

    event_id = str(data.get("event_id") or uuid4())

    try:
        # Check whether this event has already been processed.
        existing = (
            db.query(TransactionModel)
            .filter(TransactionModel.event_id == event_id)
            .first()
        )

        if existing is not None:
            return _duplicate_response(existing)

        # Load the trained model only when prediction is required.
        detector = load_trained_model()

        # Generate the same features used during model training.
        df = pd.DataFrame([data])
        df = create_features(df)

        X = df[FEATURES]

        # Generate anomaly score and Isolation Forest prediction.
        scores, predictions = detector.predict(X)

        anomaly_score = float(scores[0])
        is_anomaly = bool(predictions[0] == -1)

        # SHAP is optional. Explanation failure must not block storage.
        explanation = {}
        explanation_status = "available"

        try:
            shap_values = np.asarray(
                detector.explain(X)
            ).reshape(-1)

            if len(shap_values) != len(FEATURES):
                raise ValueError(
                    "SHAP output does not match the feature count."
                )

            explanation = {
                feature: float(value)
                for feature, value in zip(FEATURES, shap_values)
            }

        except Exception as exc:
            explanation = {}
            explanation_status = f"failed: {type(exc).__name__}"

        # Store timestamps as UTC-naive datetimes for the database.
        timestamp = pd.to_datetime(
            data["timestamp"],
            errors="raise",
            utc=True,
        ).to_pydatetime().replace(tzinfo=None)

        transaction = TransactionModel(
            event_id=event_id,
            user_id=data["user_id"],
            amount=data["amount"],
            merchant=data.get("merchant"),
            country=data.get("country"),
            timestamp=timestamp,
            risk_score=anomaly_score,
            is_anomaly=is_anomaly,
        )

        db.add(transaction)

        try:
            db.commit()

        except IntegrityError:
            # Another request may have inserted the same event first.
            db.rollback()

            existing = (
                db.query(TransactionModel)
                .filter(TransactionModel.event_id == event_id)
                .first()
            )

            if existing is not None:
                return _duplicate_response(existing)

            raise

        db.refresh(transaction)

        return {
            "transaction_id": transaction.id,
            "event_id": event_id,
            "anomaly_score": anomaly_score,
            "risk_score": anomaly_score,
            "anomaly": is_anomaly,
            "explanation": explanation,
            "explanation_status": explanation_status,
            "duplicate": False,
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()
