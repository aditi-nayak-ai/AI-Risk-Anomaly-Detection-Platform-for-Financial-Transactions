
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "clean_creditcard.csv"
)

TEMP_PATH = OUTPUT_PATH.with_suffix(".csv.tmp")


def clean_dataset():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")

    print("Reading raw dataset...", flush=True)
    df = pd.read_csv(RAW_DATA_PATH)

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    required_columns = {"Time", "Amount", "Class"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 and 1.")

    original_count = len(df)

    print("Removing exact duplicate records...", flush=True)
    df = df.drop_duplicates().reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Writing {len(df)} cleaned records...", flush=True)

    try:
        chunk_size = 25000

        with open(TEMP_PATH, "w", encoding="utf-8", newline="") as file:
            for start in range(0, len(df), chunk_size):
                chunk = df.iloc[start:start + chunk_size]

                chunk.to_csv(
                    file,
                    index=False,
                    header=(start == 0),
                )

                completed = min(start + len(chunk), len(df))
                print(
                    f"Written: {completed}/{len(df)}",
                    flush=True,
                )

        TEMP_PATH.replace(OUTPUT_PATH)

    except Exception:
        if TEMP_PATH.exists():
            TEMP_PATH.unlink()
        raise

    print("\nDataset cleaning completed successfully.")
    print(f"Original records: {original_count}")
    print(f"Duplicates removed: {original_count - len(df)}")
    print(f"Clean records: {len(df)}")
    print("\nClass distribution:")
    print(df["Class"].value_counts().sort_index())
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    clean_dataset()
