import pandas as pd
import pytest

from ml.feature_engineering import create_features, FEATURES


def test_create_features_with_valid_transaction():
    df = pd.DataFrame({
        "amount": [2500],
        "timestamp": ["2026-12-15T10:30:00Z"],
    })

    result = create_features(df)

    assert "amount_log" in result.columns
    assert "transaction_hour" in result.columns
    assert result.loc[0, "transaction_hour"] == 10
    assert result.loc[0, "amount_log"] > 0
    assert list(result[FEATURES].columns) == FEATURES


def test_create_features_does_not_modify_original_dataframe():
    df = pd.DataFrame({
        "amount": [2500],
        "timestamp": ["2026-12-15T10:30:00Z"],
    })

    original_columns = list(df.columns)

    create_features(df)

    assert list(df.columns) == original_columns


def test_create_features_rejects_missing_columns():
    df = pd.DataFrame({
        "amount": [2500],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        create_features(df)


def test_create_features_rejects_empty_dataframe():
    df = pd.DataFrame(columns=["amount", "timestamp"])

    with pytest.raises(ValueError, match="cannot be empty"):
        create_features(df)


@pytest.mark.parametrize("amount", [0, -100])
def test_create_features_rejects_non_positive_amount(amount):
    df = pd.DataFrame({
        "amount": [amount],
        "timestamp": ["2026-12-15T10:30:00Z"],
    })

    with pytest.raises(ValueError, match="greater than zero"):
        create_features(df)


@pytest.mark.parametrize("amount", [float("nan"), float("inf"), float("-inf")])
def test_create_features_rejects_non_finite_amount(amount):
    df = pd.DataFrame({
        "amount": [amount],
        "timestamp": ["2026-12-15T10:30:00Z"],
    })

    with pytest.raises(ValueError, match="finite numbers"):
        create_features(df)


def test_create_features_rejects_invalid_timestamp():
    df = pd.DataFrame({
        "amount": [2500],
        "timestamp": ["not-a-valid-timestamp"],
    })

    with pytest.raises((ValueError, TypeError)):
        create_features(df)


def test_create_features_converts_timestamp_to_utc():
    df = pd.DataFrame({
        "amount": [2500],
        "timestamp": ["2026-12-15T10:30:00+05:30"],
    })

    result = create_features(df)

    assert result.loc[0, "transaction_hour"] == 5

def test_create_features_rejects_missing_timestamp():
    df = pd.DataFrame({
        "amount": [2500],
        "timestamp": [None],
    })

    with pytest.raises(
        ValueError,
        match="Transaction timestamps cannot be missing",
    ):
        create_features(df)