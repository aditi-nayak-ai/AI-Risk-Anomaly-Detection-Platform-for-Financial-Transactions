
import builtins

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.anomaly_model import AnomalyDetector


@pytest.fixture
def training_data():
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "amount_log": rng.normal(7, 0.5, 100),
        "transaction_hour": rng.integers(8, 20, 100),
    })


@pytest.fixture
def trained_detector(training_data):
    detector = AnomalyDetector()
    detector.train(training_data)
    return detector


def test_model_training(training_data):
    detector = AnomalyDetector()
    result = detector.train(training_data)

    assert result is detector
    assert detector.is_trained is True
    assert detector.feature_names == list(training_data.columns)


def test_model_prediction(training_data, trained_detector):
    scores, predictions = trained_detector.predict(training_data.iloc[:5])

    assert len(scores) == 5
    assert len(predictions) == 5
    assert set(predictions).issubset({-1, 1})
    assert np.isfinite(scores).all()


def test_model_rejects_prediction_before_training(training_data):
    detector = AnomalyDetector()

    with pytest.raises(RuntimeError, match="not trained"):
        detector.predict(training_data.iloc[:1])


def test_model_rejects_empty_training_data():
    detector = AnomalyDetector()
    empty_data = pd.DataFrame(
        columns=["amount_log", "transaction_hour"]
    )

    with pytest.raises(ValueError, match="empty"):
        detector.train(empty_data)


def test_model_rejects_insufficient_training_data(training_data):
    detector = AnomalyDetector()

    with pytest.raises(ValueError, match="20 records"):
        detector.train(training_data.iloc[:10])


def test_model_rejects_non_dataframe_training_data():
    detector = AnomalyDetector()

    with pytest.raises(TypeError, match="pandas DataFrame"):
        detector.train(np.array([[1.0, 2.0]]))


def test_model_rejects_missing_values(training_data):
    detector = AnomalyDetector()
    invalid_data = training_data.copy()
    invalid_data.iloc[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        detector.train(invalid_data)


def test_model_rejects_non_finite_values(training_data):
    detector = AnomalyDetector()
    invalid_data = training_data.copy()
    invalid_data.iloc[0, 0] = np.inf

    with pytest.raises(ValueError, match="finite values"):
        detector.train(invalid_data)


def test_model_rejects_wrong_prediction_features(training_data, trained_detector):
    invalid_data = pd.DataFrame({"amount": [2500], "hour": [10]})

    with pytest.raises(ValueError, match="do not match"):
        trained_detector.predict(invalid_data)


def test_model_rejects_empty_prediction(training_data, trained_detector):
    with pytest.raises(ValueError, match="empty"):
        trained_detector.predict(training_data.iloc[:0])


def test_model_rejects_missing_prediction_values(training_data, trained_detector):
    invalid_data = training_data.iloc[:2].copy()
    invalid_data.iloc[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        trained_detector.predict(invalid_data)


def test_model_rejects_non_finite_prediction_values(training_data, trained_detector):
    invalid_data = training_data.iloc[:2].copy()
    invalid_data.iloc[0, 0] = np.inf

    with pytest.raises(ValueError, match="finite values"):
        trained_detector.predict(invalid_data)


def test_model_explanation(training_data, trained_detector):
    explanation = trained_detector.explain(training_data.iloc[:3])

    assert explanation is not None
    assert np.asarray(explanation).shape == (3, 2)


def test_model_rejects_explanation_before_training(training_data):
    detector = AnomalyDetector()

    with pytest.raises(RuntimeError, match="untrained"):
        detector.explain(training_data.iloc[:1])


def test_model_rejects_wrong_explanation_features(training_data, trained_detector):
    invalid_data = pd.DataFrame({"amount": [2500], "hour": [10]})

    with pytest.raises(ValueError, match="do not match"):
        trained_detector.explain(invalid_data)


def test_model_rejects_empty_explanation(training_data, trained_detector):
    with pytest.raises(ValueError, match="empty"):
        trained_detector.explain(training_data.iloc[:0])


def test_model_rejects_missing_explanation_values(training_data, trained_detector):
    invalid_data = training_data.iloc[:2].copy()
    invalid_data.iloc[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        trained_detector.explain(invalid_data)


def test_model_rejects_non_finite_explanation_values(training_data, trained_detector):
    invalid_data = training_data.iloc[:2].copy()
    invalid_data.iloc[0, 0] = np.inf

    with pytest.raises(ValueError, match="finite values"):
        trained_detector.explain(invalid_data)


def test_model_rejects_missing_shap_dependency(
    training_data, trained_detector, monkeypatch
):
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "shap":
            raise ImportError("Simulated missing SHAP dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(RuntimeError, match="SHAP is required"):
        trained_detector.explain(training_data.iloc[:1])


def test_model_rejects_shap_explainer_failure(
    training_data, trained_detector, monkeypatch
):
    import shap

    def failing_explainer(model):
        raise RuntimeError("Simulated SHAP explainer failure")

    monkeypatch.setattr(shap, "TreeExplainer", failing_explainer)

    with pytest.raises(RuntimeError, match="SHAP explainer failure"):
        trained_detector.explain(training_data.iloc[:1])


def test_model_save_and_reload(training_data, trained_detector, tmp_path):
    model_path = tmp_path / "test_model.joblib"

    trained_detector.save(str(model_path))

    assert model_path.exists()
    assert model_path.stat().st_size > 0

    loaded_detector = AnomalyDetector()
    loaded_detector.load(str(model_path))

    assert loaded_detector.is_trained is True

    original_scores, original_predictions = trained_detector.predict(
        training_data.iloc[:5]
    )
    loaded_scores, loaded_predictions = loaded_detector.predict(
        training_data.iloc[:5]
    )

    np.testing.assert_allclose(original_scores, loaded_scores)
    np.testing.assert_array_equal(original_predictions, loaded_predictions)


def test_model_rejects_missing_artifact(tmp_path):
    detector = AnomalyDetector()
    missing_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        detector.load(str(missing_path))


def test_model_rejects_empty_artifact(tmp_path):
    detector = AnomalyDetector()
    empty_path = tmp_path / "empty_model.joblib"
    empty_path.write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="empty"):
        detector.load(str(empty_path))


def test_model_rejects_invalid_artifact(tmp_path):
    detector = AnomalyDetector()
    invalid_path = tmp_path / "invalid_model.joblib"
    invalid_path.write_bytes(b"invalid")

    with pytest.raises(Exception):
        detector.load(str(invalid_path))


def test_model_rejects_invalid_artifact_structure(tmp_path):
    detector = AnomalyDetector()
    invalid_path = tmp_path / "invalid_structure.joblib"

    joblib.dump({"wrong_key": "value"}, invalid_path)

    with pytest.raises(ValueError, match="missing required fields"):
        detector.load(str(invalid_path))


def test_model_rejects_unfitted_artifact(tmp_path):
    detector = AnomalyDetector()
    invalid_path = tmp_path / "unfitted_model.joblib"

    joblib.dump({
        "model": detector.model,
        "feature_names": ["amount_log", "transaction_hour"],
    }, invalid_path)

    with pytest.raises(Exception):
        detector.load(str(invalid_path))


def test_model_rejects_untrained_save(tmp_path):
    detector = AnomalyDetector()

    with pytest.raises(RuntimeError, match="untrained"):
        detector.save(str(tmp_path / "model.joblib"))


def test_model_rejects_non_dictionary_artifact(tmp_path):
    detector = AnomalyDetector()
    invalid_path = tmp_path / "non_dictionary_model.joblib"

    joblib.dump(["invalid", "artifact"], invalid_path)

    with pytest.raises(ValueError, match="Invalid model artifact format"):
        detector.load(str(invalid_path))
