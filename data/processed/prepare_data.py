
from pathlib import Path

import pandas as pd

from ml.feature_engineering import create_features, FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "transactions.csv"
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_processed.csv"
)


def prepare_data():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    required_columns = {
        "user_id",
        "amount",
        "merchant",
        "country",
        "timestamp",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {sorted(missing_columns)}"
        )

    df = create_features(df)

    # Keep original transaction information and model features.
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print("Data preprocessing completed successfully.")
    print(f"Transactions processed: {len(df)}")
    print(f"Features generated: {FEATURES}")
    print(f"Output saved to: {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    prepare_data()
