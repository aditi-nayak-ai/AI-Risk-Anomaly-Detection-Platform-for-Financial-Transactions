
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "clean_creditcard.csv"
)

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"


def split_dataset():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not df["Time"].is_monotonic_increasing:
        raise ValueError("Dataset must be chronologically sorted.")

    split_index = int(len(df) * 0.8)

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    if train["Time"].max() >= test["Time"].min():
        raise ValueError("Training and testing periods overlap.")

    if train["Class"].nunique() != 2 or test["Class"].nunique() != 2:
        raise ValueError("Both datasets must contain both classes.")

    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print("Chronological split completed.")
    print(f"Training records: {len(train)}")
    print(f"Training fraud cases: {int(train['Class'].sum())}")
    print(f"Testing records: {len(test)}")
    print(f"Testing fraud cases: {int(test['Class'].sum())}")
    print(f"Last training time: {train['Time'].max()}")
    print(f"First testing time: {test['Time'].min()}")
    print(f"Training file: {TRAIN_PATH}")
    print(f"Testing file: {TEST_PATH}")


if __name__ == "__main__":
    split_dataset()
