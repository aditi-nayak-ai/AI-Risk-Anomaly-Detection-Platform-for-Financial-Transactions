
import asyncio

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api import main as main_module
from api.main import app
from api.schemas import Transaction

client = TestClient(app)


def valid_transaction():
    return {
        "user_id": 101,
        "amount": 2500.0,
        "merchant": "Amazon",
        "country": "IN",
        "timestamp": "2026-12-15T10:30:00Z",
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_root_returns_404_when_dashboard_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "STATIC_DIR", tmp_path)

    response = client.get("/")

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Dashboard file not found."
    }


def test_openapi_documentation():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == (
        "AI Risk & Anomaly Detection Platform"
    )


def test_predict_rejects_zero_user_id():
    payload = valid_transaction()
    payload["user_id"] = 0

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_negative_amount():
    payload = valid_transaction()
    payload["amount"] = -100

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_invalid_timestamp():
    payload = valid_transaction()
    payload["timestamp"] = "invalid-date"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_invalid_country():
    payload = valid_transaction()
    payload["country"] = "IND"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_unexpected_fields():
    payload = valid_transaction()
    payload["unexpected_field"] = "invalid"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_503_when_model_unavailable(monkeypatch):
    def fail_prediction(data):
        raise RuntimeError("Model is not available.")

    monkeypatch.setattr(
        main_module,
        "predict_and_store",
        fail_prediction,
    )

    response = client.post("/predict", json=valid_transaction())

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Model is not available."
    }


def test_predict_returns_422_for_prediction_value_error(monkeypatch):
    def fail_prediction(data):
        raise ValueError("Invalid transaction features.")

    monkeypatch.setattr(
        main_module,
        "predict_and_store",
        fail_prediction,
    )

    response = client.post("/predict", json=valid_transaction())

    assert response.status_code == 422
    assert response.json() == {
        "detail": "Invalid transaction features."
    }


def test_application_lifespan_initializes_database(monkeypatch):
    calls = []

    def fake_initialize_database():
        calls.append(True)

    monkeypatch.setattr(
        main_module,
        "initialize_database",
        fake_initialize_database,
    )

    async def run_lifespan():
        async with main_module.lifespan(app):
            assert len(calls) == 1

    asyncio.run(run_lifespan())

    assert calls == [True]


def test_transaction_rejects_non_finite_amount():
    payload = valid_transaction()
    payload["amount"] = float("inf")

    with pytest.raises(ValidationError):
        Transaction(**payload)


def test_predict_rejects_blank_merchant():
    payload = valid_transaction()
    payload["merchant"] = "   "

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

def test_validate_amount_rejects_non_finite_value():
    with pytest.raises(
        ValueError,
        match="Transaction amount must be finite.",
    ):
        Transaction.validate_amount(float("inf"))