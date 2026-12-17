
import numpy as np
import pandas as pd
import pytest

from ml import train_model as training_module


def create_dataset(rows=30, start_step=1, fraud_count=5):
    rng = np.random.default_rng(42)

    labels = np.zeros(rows, dtype=int)
    labels[:fraud_count] = 1

    return pd.DataFrame({
        "step": np.arange(start_step, start_step + rows),
        "amount_log": rng.normal(7, 0.5, rows),
        "transaction_hour": rng.integers(0, 24, rows),
        "isFraud": labels,
    })


def configure_datasets(monkeypatch, tmp_path):
    train_path = tmp_path / "paysim_train.csv"
    validation_path = tmp_path / "paysim_validation.csv"
    test_path = tmp_path / "paysim_test.csv"
    model_path = tmp_path / "model.joblib"

    create_dataset(100, 1, 5).to_csv(train_path, index=False)
    create_dataset(40, 101, 5).to_csv(validation_path, index=False)
    create_dataset(40, 141, 5).to_csv(test_path, index=False)

    monkeypatch.setattr(training_module, "TRAIN_PATH", train_path)
    monkeypatch.setattr(training_module, "VALIDATION_PATH", validation_path)
    monkeypatch.setattr(training_module, "TEST_PATH", test_path)
    monkeypatch.setattr(training_module, "MODEL_PATH", model_path)

    return train_path, validation_path, test_path, model_path


def test_train_model_success(monkeypatch, tmp_path):
    _, _, _, model_path = configure_datasets(monkeypatch, tmp_path)

    training_module.train_model()

    assert model_path.exists()
    assert model_path.stat().st_size > 2


def test_train_model_rejects_missing_training_dataset(
    monkeypatch, tmp_path
):
    configure_datasets(monkeypatch, tmp_path)
    training_module.TRAIN_PATH.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Training dataset not found",
    ):
        training_module.train_model()


def test_train_model_rejects_empty_dataset(monkeypatch, tmp_path):
    _, validation_path, _, _ = configure_datasets(
        monkeypatch, tmp_path
    )

    pd.DataFrame(
        columns=[
            "step",
            "amount_log",
            "transaction_hour",
            "isFraud",
        ]
    ).to_csv(validation_path, index=False)

    with pytest.raises(ValueError, match="cannot be empty"):
        training_module.train_model()


def test_train_model_rejects_insufficient_training_records(
    monkeypatch, tmp_path
):
    train_path, _, _, _ = configure_datasets(monkeypatch, tmp_path)

    create_dataset(10, 1, 2).to_csv(train_path, index=False)

    with pytest.raises(ValueError, match="At least 20"):
        training_module.train_model()


def test_train_model_rejects_missing_features(monkeypatch, tmp_path):
    train_path, _, _, _ = configure_datasets(monkeypatch, tmp_path)

    df = create_dataset()
    df = df.drop(columns=["amount_log"])
    df.to_csv(train_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        training_module.train_model()


def test_train_model_rejects_missing_feature_values(
    monkeypatch, tmp_path
):
    train_path, _, _, _ = configure_datasets(monkeypatch, tmp_path)

    df = create_dataset()
    df.loc[0, "amount_log"] = np.nan
    df.to_csv(train_path, index=False)

    with pytest.raises(ValueError, match="missing values"):
        training_module.train_model()


def test_train_model_rejects_non_finite_values(
    monkeypatch, tmp_path
):
    train_path, _, _, _ = configure_datasets(monkeypatch, tmp_path)

    df = create_dataset()
    df.loc[0, "amount_log"] = np.inf
    df.to_csv(train_path, index=False)

    with pytest.raises(ValueError, match="finite values"):
        training_module.train_model()


def test_train_model_rejects_invalid_labels(
    monkeypatch, tmp_path
):
    train_path, _, _, _ = configure_datasets(monkeypatch, tmp_path)

    df = create_dataset()
    df.loc[0, "isFraud"] = 2
    df.to_csv(train_path, index=False)

    with pytest.raises(ValueError, match="only 0 and 1"):
        training_module.train_model()


def test_train_model_rejects_single_class_validation(
    monkeypatch, tmp_path
):
    _, validation_path, _, _ = configure_datasets(
        monkeypatch, tmp_path
    )

    df = create_dataset()
    df["isFraud"] = 0
    df.to_csv(validation_path, index=False)

    with pytest.raises(ValueError, match="both fraud and non-fraud"):
        training_module.train_model()


def test_train_model_rejects_single_class_test(
    monkeypatch, tmp_path
):
    _, _, test_path, _ = configure_datasets(
        monkeypatch, tmp_path
    )

    df = create_dataset()
    df["isFraud"] = 0
    df.to_csv(test_path, index=False)

    with pytest.raises(ValueError, match="both fraud and non-fraud"):
        training_module.train_model()


def test_train_model_rejects_training_validation_overlap(
    monkeypatch, tmp_path
):
    _, validation_path, _, _ = configure_datasets(
        monkeypatch, tmp_path
    )

    df = pd.read_csv(validation_path)
    df.loc[0, "step"] = 100
    df.to_csv(validation_path, index=False)

    with pytest.raises(ValueError, match="ranges overlap"):
        training_module.train_model()


def test_train_model_rejects_validation_test_overlap(
    monkeypatch, tmp_path
):
    _, _, test_path, _ = configure_datasets(
        monkeypatch, tmp_path
    )

    df = pd.read_csv(test_path)
    df.loc[0, "step"] = 140
    df.to_csv(test_path, index=False)

    with pytest.raises(ValueError, match="ranges overlap"):
        training_module.train_model()


def test_training_labels_are_not_used_for_fitting(
    monkeypatch, tmp_path
):
    configure_datasets(monkeypatch, tmp_path)

    captured = {}

    class FakeDetector:
        def __init__(self):
            self.anomaly_threshold = None

        def train(self, X):
            captured["columns"] = list(X.columns)
            captured["rows"] = len(X)
            return self

        def predict(self, X):
            scores = np.linspace(0.5, -0.5, len(X))
            return scores, np.ones(len(X), dtype=int)

        def set_anomaly_threshold(self, threshold):
            captured["threshold"] = threshold
            self.anomaly_threshold = threshold

        def save(self, path):
            captured["saved"] = path

    monkeypatch.setattr(
        training_module,
        "AnomalyDetector",
        FakeDetector,
    )

    training_module.train_model()

    assert captured["columns"] == [
        "amount_log",
        "transaction_hour",
    ]
    assert captured["rows"] == 100
    assert np.isfinite(captured["threshold"])
    assert "saved" in captured


def test_training_script_uses_validation_for_threshold(
    monkeypatch, tmp_path
):
    configure_datasets(monkeypatch, tmp_path)

    captured = {}

    class FakeDetector:
        def __init__(self):
            self.anomaly_threshold = None

        def train(self, X):
            captured["training_rows"] = len(X)
            return self

        def predict(self, X):
            captured.setdefault("prediction_rows", []).append(len(X))

            scores = np.linspace(0.5, -0.5, len(X))
            return scores, np.ones(len(X), dtype=int)

        def set_anomaly_threshold(self, threshold):
            captured["threshold"] = threshold
            self.anomaly_threshold = threshold

        def save(self, path):
            captured["saved"] = True

    monkeypatch.setattr(
        training_module,
        "AnomalyDetector",
        FakeDetector,
    )

    training_module.train_model()

    assert captured["training_rows"] == 100
    assert captured["prediction_rows"] == [40, 40]
    assert np.isfinite(captured["threshold"])
    assert captured["saved"] is True
