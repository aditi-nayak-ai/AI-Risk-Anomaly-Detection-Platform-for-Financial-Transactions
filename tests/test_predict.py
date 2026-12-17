
import numpy as np
import pytest

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from db.database import Base
from db.models import Transaction as TransactionModel

from api import predict as predict_module


def valid_transaction():
    return {
        "user_id": 101,
        "amount": 2500.0,
        "merchant": "Amazon",
        "country": "IN",
        "timestamp": "2026-12-15T10:30:00Z",
    }


class FakeQuery:
    def __init__(self, session):
        self.session = session

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        self.session.first_calls += 1

        if self.session.first_calls == 1:
            return self.session.initial_transaction

        return self.session.concurrent_transaction


class FakeSession:
    def __init__(
        self,
        initial_transaction=None,
        concurrent_transaction=None,
    ):
        self.initial_transaction = initial_transaction
        self.concurrent_transaction = concurrent_transaction
        self.first_calls = 0
        self.added_object = None
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def query(self, model):
        return FakeQuery(self)

    def add(self, obj):
        self.added_object = obj

    def commit(self):
        self.committed = True

    def refresh(self, obj):
        obj.id = 123

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


class FakeDetector:
    is_trained = True

    def predict(self, X):
        return np.array([-0.25]), np.array([-1])

    def explain(self, X):
        return np.array([[0.1, 0.2]])


def test_predict_and_store_success(monkeypatch):
    session = FakeSession()
    detector = FakeDetector()

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)
    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: detector,
    )

    result = predict_module.predict_and_store(valid_transaction())

    assert result["transaction_id"] == 123
    assert result["anomaly"] is True
    assert result["anomaly_score"] == pytest.approx(-0.25)
    assert result["risk_score"] == pytest.approx(-0.25)
    assert result["explanation_status"] == "available"
    assert result["explanation"] == {
        "amount_log": pytest.approx(0.1),
        "transaction_hour": pytest.approx(0.2),
    }

    assert session.added_object is not None
    assert session.added_object.event_id is not None
    assert session.committed is True
    assert session.rolled_back is False
    assert session.closed is True


def test_predict_and_store_normal_transaction(monkeypatch):
    session = FakeSession()
    detector = FakeDetector()

    detector.predict = lambda X: (
        np.array([0.15]),
        np.array([1]),
    )

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)
    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: detector,
    )

    result = predict_module.predict_and_store(valid_transaction())

    assert result["anomaly"] is False
    assert session.committed is True
    assert session.closed is True


def test_predict_and_store_rolls_back_on_failure(monkeypatch):
    session = FakeSession()

    class FailingDetector:
        def predict(self, X):
            raise RuntimeError("Prediction failed")

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)
    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: FailingDetector(),
    )

    with pytest.raises(RuntimeError, match="Prediction failed"):
        predict_module.predict_and_store(valid_transaction())

    assert session.rolled_back is True
    assert session.committed is False
    assert session.closed is True


def test_predict_continues_when_shap_explanation_fails(monkeypatch):
    session = FakeSession()

    class ShapFailingDetector(FakeDetector):
        def explain(self, X):
            raise ValueError("SHAP explanation failed")

    detector = ShapFailingDetector()

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)
    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: detector,
    )

    result = predict_module.predict_and_store(valid_transaction())

    assert result["transaction_id"] == 123
    assert result["anomaly"] is True
    assert result["explanation"] == {}
    assert result["explanation_status"] == "failed: ValueError"
    assert session.committed is True
    assert session.rolled_back is False
    assert session.closed is True


def test_duplicate_event_skips_prediction(monkeypatch):
    event_id = str(uuid4())

    existing = SimpleNamespace(
        id=456,
        event_id=event_id,
        risk_score=-0.35,
        is_anomaly=True,
    )

    session = FakeSession(initial_transaction=existing)

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)

    def unexpected_model_load():
        pytest.fail("Duplicate event must not trigger model prediction.")

    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        unexpected_model_load,
    )

    data = valid_transaction()
    data["event_id"] = event_id

    result = predict_module.predict_and_store(data)

    assert result["duplicate"] is True
    assert result["transaction_id"] == 456
    assert result["event_id"] == event_id
    assert result["anomaly_score"] == pytest.approx(-0.35)
    assert result["explanation"] == {}
    assert result["explanation_status"] == "not_recomputed_duplicate"

    assert session.added_object is None
    assert session.committed is False
    assert session.rolled_back is False
    assert session.closed is True


def test_concurrent_duplicate_returns_existing_transaction(monkeypatch):
    event_id = str(uuid4())

    existing = SimpleNamespace(
        id=789,
        event_id=event_id,
        risk_score=-0.45,
        is_anomaly=True,
    )

    session = FakeSession(
        initial_transaction=None,
        concurrent_transaction=existing,
    )

    def raise_integrity_error():
        raise IntegrityError(
            "INSERT INTO transactions",
            {},
            Exception("UNIQUE constraint failed"),
        )

    session.commit = raise_integrity_error

    detector = FakeDetector()

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)
    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: detector,
    )

    data = valid_transaction()
    data["event_id"] = event_id

    result = predict_module.predict_and_store(data)

    assert result["duplicate"] is True
    assert result["transaction_id"] == 789
    assert result["event_id"] == event_id
    assert result["anomaly_score"] == pytest.approx(-0.45)
    assert result["explanation_status"] == "not_recomputed_duplicate"

    assert session.added_object is not None
    assert session.rolled_back is True
    assert session.closed is True
    assert session.first_calls == 2


def test_model_loading_rejects_missing_artifact(monkeypatch, tmp_path):
    missing_model = tmp_path / "missing_model.joblib"

    monkeypatch.setattr(predict_module, "MODEL_PATH", missing_model)
    monkeypatch.setattr(predict_module.model, "is_trained", False)

    with pytest.raises(RuntimeError, match="valid trained model"):
        predict_module.load_trained_model()


def test_model_loading_rejects_invalid_artifact(monkeypatch, tmp_path):
    invalid_model = tmp_path / "invalid_model.joblib"
    invalid_model.write_bytes(b"xx")

    monkeypatch.setattr(predict_module, "MODEL_PATH", invalid_model)
    monkeypatch.setattr(predict_module.model, "is_trained", False)

    with pytest.raises(RuntimeError, match="valid trained model"):
        predict_module.load_trained_model()


def test_model_loading_loads_valid_artifact(monkeypatch, tmp_path):
    valid_model = tmp_path / "valid_model.joblib"
    valid_model.write_bytes(b"valid model artifact")

    loaded_paths = []

    def fake_load(path):
        loaded_paths.append(path)
        predict_module.model.is_trained = True
        return predict_module.model

    monkeypatch.setattr(predict_module, "MODEL_PATH", valid_model)
    monkeypatch.setattr(predict_module.model, "is_trained", False)
    monkeypatch.setattr(predict_module.model, "load", fake_load)

    result = predict_module.load_trained_model()

    assert result is predict_module.model
    assert result.is_trained is True
    assert loaded_paths == [str(valid_model)]


def test_model_loading_reuses_loaded_model(monkeypatch, tmp_path):
    valid_model = tmp_path / "valid_model.joblib"
    valid_model.write_bytes(b"valid model artifact")

    monkeypatch.setattr(predict_module, "MODEL_PATH", valid_model)
    monkeypatch.setattr(predict_module.model, "is_trained", True)

    def unexpected_load(path):
        pytest.fail("Already trained model should not be loaded again.")

    monkeypatch.setattr(predict_module.model, "load", unexpected_load)

    result = predict_module.load_trained_model()

    assert result is predict_module.model
    assert result.is_trained is True


def test_model_loading_rejects_untrained_model(monkeypatch, tmp_path):
    model_path = tmp_path / "untrained_model.joblib"
    model_path.write_bytes(b"valid artifact")

    monkeypatch.setattr(predict_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(predict_module.model, "is_trained", False)
    monkeypatch.setattr(
        predict_module.model,
        "load",
        lambda path: None,
    )

    with pytest.raises(RuntimeError, match="valid trained model"):
        predict_module.load_trained_model()


def test_predict_handles_mismatched_shap_output(monkeypatch):
    session = FakeSession()

    class MismatchedShapDetector(FakeDetector):
        def explain(self, X):
            return np.array([[0.1]])

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)
    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: MismatchedShapDetector(),
    )

    result = predict_module.predict_and_store(valid_transaction())

    assert result["explanation"] == {}
    assert result["explanation_status"] == "failed: ValueError"
    assert session.committed is True
    assert session.closed is True


def test_predict_reraises_integrity_error_without_duplicate(monkeypatch):
    session = FakeSession()

    def raise_integrity_error():
        raise IntegrityError(
            "INSERT INTO transactions",
            {},
            Exception("Database constraint failed"),
        )

    session.commit = raise_integrity_error

    monkeypatch.setattr(predict_module, "SessionLocal", lambda: session)
    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: FakeDetector(),
    )

    with pytest.raises(IntegrityError):
        predict_module.predict_and_store(valid_transaction())

    assert session.first_calls == 2
    assert session.rolled_back is True
    assert session.closed is True


def test_prediction_persists_transaction_in_real_database(
    monkeypatch,
    tmp_path,
):
    database_path = tmp_path / "integration.db"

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

    prediction_calls = []

    class IntegrationDetector:
        def predict(self, X):
            prediction_calls.append("predict")

            assert len(X) == 1
            assert list(X.columns) == [
                "amount_log",
                "transaction_hour",
            ]

            return np.array([-0.42]), np.array([-1])

        def explain(self, X):
            return np.array([[0.15, 0.25]])

    detector = IntegrationDetector()

    monkeypatch.setattr(
        predict_module,
        "SessionLocal",
        TestSessionLocal,
    )

    monkeypatch.setattr(
        predict_module,
        "load_trained_model",
        lambda: detector,
    )

    event_id = str(uuid4())

    data = valid_transaction()
    data["event_id"] = event_id

    try:
        result = predict_module.predict_and_store(data)

        assert result["duplicate"] is False
        assert result["event_id"] == event_id
        assert result["anomaly"] is True
        assert result["anomaly_score"] == pytest.approx(-0.42)
        assert result["risk_score"] == pytest.approx(-0.42)
        assert result["explanation_status"] == "available"

        with TestSessionLocal() as db:
            stored = (
                db.query(TransactionModel)
                .filter_by(event_id=event_id)
                .one()
            )

            assert stored.id is not None
            assert stored.user_id == 101
            assert stored.amount == pytest.approx(2500.0)
            assert stored.merchant == "Amazon"
            assert stored.country == "IN"
            assert stored.risk_score == pytest.approx(-0.42)
            assert stored.is_anomaly is True

        # Verify that processing the same event does not insert
        # another transaction or execute prediction again.
        duplicate_result = predict_module.predict_and_store(data)

        assert duplicate_result["duplicate"] is True
        assert duplicate_result["event_id"] == event_id
        assert duplicate_result["anomaly_score"] == pytest.approx(-0.42)
        assert duplicate_result["explanation_status"] == (
            "not_recomputed_duplicate"
        )

        assert prediction_calls == ["predict"]

        with TestSessionLocal() as db:
            transaction_count = (
                db.query(TransactionModel)
                .filter_by(event_id=event_id)
                .count()
            )

            assert transaction_count == 1

    finally:
        engine.dispose()
