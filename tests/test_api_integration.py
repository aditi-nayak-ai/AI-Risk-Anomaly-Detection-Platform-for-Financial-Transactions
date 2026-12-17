
from uuid import uuid4

import numpy as np
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.main import app
from api import main as main_module
from api import predict as predict_module

from db.database import Base
from db.models import Transaction as TransactionModel


@pytest.fixture
def integration_database(tmp_path, monkeypatch):
    database_path = tmp_path / "api_integration.db"

    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(bind=engine)

    TestSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    # Prevent FastAPI lifespan from initializing the configured
    # application database during these integration tests.
    monkeypatch.setattr(
        main_module,
        "initialize_database",
        lambda: None,
    )

    # Route prediction persistence to the temporary database.
    monkeypatch.setattr(
        predict_module,
        "SessionLocal",
        TestSessionLocal,
    )

    try:
        yield TestSessionLocal
    finally:
        engine.dispose()


class IntegrationDetector:
    def predict(self, X):
        assert len(X) == 1

        assert list(X.columns) == [
            "amount_log",
            "transaction_hour",
        ]

        return np.array([-0.42]), np.array([-1])

    def explain(self, X):
        return np.array([[0.15, 0.25]])


def valid_transaction():
    return {
        "event_id": str(uuid4()),
        "user_id": 101,
        "amount": 2500.0,
        "merchant": "Amazon",
        "country": "IN",
        "timestamp": "2026-12-15T10:30:00Z",
    }


def test_predict_endpoint_persists_transaction(
    integration_database,
    monkeypatch,
):
    detector = IntegrationDetector()
    prediction_calls = []

    def fake_load_model():
        prediction_calls.append("loaded")
        return detector

    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        fake_load_model,
    )

    payload = valid_transaction()

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["transaction_id"] is not None
    assert result["event_id"] == payload["event_id"]
    assert result["anomaly"] is True
    assert result["anomaly_score"] == pytest.approx(-0.42)
    assert result["risk_score"] == pytest.approx(-0.42)
    assert result["explanation_status"] == "available"
    assert result["duplicate"] is False

    with integration_database() as db:
        stored = (
            db.query(TransactionModel)
            .filter_by(event_id=payload["event_id"])
            .one()
        )

        assert stored.user_id == 101
        assert stored.amount == pytest.approx(2500.0)
        assert stored.merchant == "Amazon"
        assert stored.country == "IN"
        assert stored.risk_score == pytest.approx(-0.42)
        assert stored.is_anomaly is True

    assert prediction_calls == ["loaded"]


def test_predict_endpoint_handles_duplicate_event(
    integration_database,
    monkeypatch,
):
    detector = IntegrationDetector()
    prediction_calls = []

    def fake_load_model():
        prediction_calls.append("loaded")
        return detector

    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        fake_load_model,
    )

    payload = valid_transaction()

    with TestClient(app) as client:
        first_response = client.post("/predict", json=payload)
        second_response = client.post("/predict", json=payload)

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    first_result = first_response.json()
    second_result = second_response.json()

    assert first_result["duplicate"] is False
    assert second_result["duplicate"] is True

    assert (
        second_result["transaction_id"]
        == first_result["transaction_id"]
    )

    assert second_result["event_id"] == payload["event_id"]
    assert second_result["anomaly"] is True
    assert second_result["explanation_status"] == (
        "not_recomputed_duplicate"
    )

    assert prediction_calls == ["loaded"]

    with integration_database() as db:
        count = (
            db.query(TransactionModel)
            .filter_by(event_id=payload["event_id"])
            .count()
        )

        assert count == 1


def test_predict_endpoint_returns_503_when_model_is_unavailable(
    integration_database,
    monkeypatch,
):
    def fail_model_loading():
        raise RuntimeError("Model is not available.")

    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        fail_model_loading,
    )

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=valid_transaction(),
        )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Model is not available."
    }

    with integration_database() as db:
        assert db.query(TransactionModel).count() == 0
