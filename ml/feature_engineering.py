import numpy as np
import pandas as pd


FEATURES = [
    "amount_log",
    "transaction_hour",
]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate consistent features for transaction anomaly detection.

    Timestamps are interpreted in UTC.
    Transaction velocity is intentionally excluded until
    historical transaction data is available during inference.
    """

    required_columns = {"amount", "timestamp"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Transaction dataset cannot be empty.")

    df = df.copy()

    # Validate transaction amounts
    df["amount"] = pd.to_numeric(df["amount"], errors="raise")

    amounts = df["amount"].to_numpy(dtype=float)

    if not np.isfinite(amounts).all():
        raise ValueError("Transaction amounts must be finite numbers.")

    if (amounts <= 0).any():
        raise ValueError("Transaction amounts must be greater than zero.")

    # Log transformation reduces the impact of large amounts
    df["amount_log"] = np.log1p(df["amount"])

    # Parse timestamps consistently using UTC
    timestamps = pd.to_datetime(
        df["timestamp"],
        errors="raise",
        utc=True
    )

    if timestamps.isna().any():
        raise ValueError("Transaction timestamps cannot be missing.")

    df["transaction_hour"] = timestamps.dt.hour

    return df
