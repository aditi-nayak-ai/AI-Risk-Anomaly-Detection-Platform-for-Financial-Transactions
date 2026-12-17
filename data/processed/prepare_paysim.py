
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_OUTPUT = PROCESSED_DIR / "paysim_train.csv"
VALIDATION_OUTPUT = PROCESSED_DIR / "paysim_validation.csv"
TEST_OUTPUT = PROCESSED_DIR / "paysim_test.csv"

SAMPLE_SIZE = 100_000
RANDOM_STATE = 42
CHUNK_SIZE = 200_000

TRAIN_LAST_STEP = 322
VALIDATION_LAST_STEP = 377

FEATURE_COLUMNS = [
    "step",
    "amount_log",
    "transaction_hour",
    "isFraud",
]


def prepare_data():
    if not RAW_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"PaySim dataset not found: {RAW_DATA_PATH}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_STATE)

    train_reservoir = pd.DataFrame({
    "step": pd.Series(dtype="int64"),
    "amount_log": pd.Series(dtype="float64"),
    "transaction_hour": pd.Series(dtype="int64"),
    "isFraud": pd.Series(dtype="int64"),
    "_sample_key": pd.Series(dtype="float64"),
})

    output_paths = {
        "validation": VALIDATION_OUTPUT,
        "test": TEST_OUTPUT,
    }

    temporary_paths = {
        name: Path(str(path) + ".tmp")
        for name, path in output_paths.items()
    }

    train_temporary = Path(str(TRAIN_OUTPUT) + ".tmp")

    # Remove only temporary outputs from an earlier interrupted run.
    for path in [
        train_temporary,
        *temporary_paths.values(),
    ]:
        if path.exists():
            path.unlink()

    total_rows = 0
    valid_rows = 0
    excluded_amount_rows = 0

    partition_counts = {
        "train": 0,
        "validation": 0,
        "test": 0,
    }

    fraud_counts = {
        "train": 0,
        "validation": 0,
        "test": 0,
    }

    previous_last_step = None

    try:
        for chunk in pd.read_csv(
            RAW_DATA_PATH,
            usecols=["step", "amount", "isFraud"],
            chunksize=CHUNK_SIZE,
        ):
            total_rows += len(chunk)

            chunk["amount"] = pd.to_numeric(
                chunk["amount"],
                errors="raise",
            )

            chunk["step"] = pd.to_numeric(
                chunk["step"],
                errors="raise",
            )

            chunk["isFraud"] = pd.to_numeric(
                chunk["isFraud"],
                errors="raise",
            )

            if not chunk["step"].is_monotonic_increasing:
                raise ValueError(
                    "Source dataset is not chronologically sorted."
                )

            first_step = chunk["step"].iloc[0]

            if (
                previous_last_step is not None
                and first_step < previous_last_step
            ):
                raise ValueError(
                    "Chronological ordering changed between chunks."
                )

            previous_last_step = chunk["step"].iloc[-1]

            excluded_amount_rows += int(
                (chunk["amount"] <= 0).sum()
            )

            valid_mask = (
                np.isfinite(chunk["amount"])
                & np.isfinite(chunk["step"])
                & (chunk["amount"] > 0)
                & (chunk["step"] >= 1)
                & (chunk["step"] % 1 == 0)
                & chunk["isFraud"].isin([0, 1])
            )

            chunk = chunk.loc[valid_mask].copy()

            if chunk.empty:
                continue

            valid_rows += len(chunk)

            chunk["step"] = chunk["step"].astype("int64")

            chunk["amount_log"] = np.log1p(
                chunk["amount"].astype(float)
            )

            # PaySim step is an elapsed simulation hour.
            # Convert it to the same 0-23 numerical range
            # used by the API's UTC transaction_hour feature.
            chunk["transaction_hour"] = (
                chunk["step"] - 1
            ) % 24

            chunk = chunk[FEATURE_COLUMNS]

            train_part = chunk.loc[
                chunk["step"] <= TRAIN_LAST_STEP
            ].copy()

            validation_part = chunk.loc[
                (chunk["step"] > TRAIN_LAST_STEP)
                & (chunk["step"] <= VALIDATION_LAST_STEP)
            ].copy()

            test_part = chunk.loc[
                chunk["step"] > VALIDATION_LAST_STEP
            ].copy()

            # Uniform random-priority sampling across the
            # complete training period.
            if not train_part.empty:
                partition_counts["train"] += len(train_part)
                fraud_counts["train"] += int(
                    train_part["isFraud"].sum()
                )

                train_part["_sample_key"] = rng.random(
                    len(train_part)
                )

                combined = pd.concat(
                    [train_reservoir, train_part],
                    ignore_index=True,
                )

                train_reservoir = (
                    combined
                    .nsmallest(
                        SAMPLE_SIZE,
                        columns="_sample_key",
                    )
                    .reset_index(drop=True)
                )

            # Preserve every valid validation transaction.
            if not validation_part.empty:
                partition_counts["validation"] += len(
                    validation_part
                )

                fraud_counts["validation"] += int(
                    validation_part["isFraud"].sum()
                )

                validation_part.to_csv(
                    temporary_paths["validation"],
                    mode="a",
                    header=not temporary_paths["validation"].exists(),
                    index=False,
                )

            # Preserve every valid test transaction.
            if not test_part.empty:
                partition_counts["test"] += len(test_part)

                fraud_counts["test"] += int(
                    test_part["isFraud"].sum()
                )

                test_part.to_csv(
                    temporary_paths["test"],
                    mode="a",
                    header=not temporary_paths["test"].exists(),
                    index=False,
                )

        if len(train_reservoir) < 20:
            raise ValueError(
                "Insufficient training transactions."
            )

        if (
            partition_counts["validation"] == 0
            or partition_counts["test"] == 0
        ):
            raise ValueError(
                "Validation or test partition is empty."
            )

        train_output = (
            train_reservoir[FEATURE_COLUMNS]
            .sort_values("step")
            .reset_index(drop=True)
        )

        train_output.to_csv(
            train_temporary,
            index=False,
        )

        # Publish the completed datasets only after preprocessing
        # succeeds. Temporary files are on the same filesystem.
        train_temporary.replace(TRAIN_OUTPUT)

        temporary_paths["validation"].replace(
            VALIDATION_OUTPUT
        )

        temporary_paths["test"].replace(TEST_OUTPUT)

    except Exception:
        for path in [
            train_temporary,
            *temporary_paths.values(),
        ]:
            if path.exists():
                path.unlink()

        raise

    print("\nPaySim chronological preprocessing completed.")
    print("=" * 55)

    print(f"Source rows: {total_rows:,}")
    print(f"Valid rows: {valid_rows:,}")
    print(
        "Non-positive amounts excluded:",
        f"{excluded_amount_rows:,}",
    )

    print("\nPARTITION SUMMARY")

    for name in ["train", "validation", "test"]:
        count = partition_counts[name]
        fraud = fraud_counts[name]

        print(f"\n{name.upper()}")
        print(f"Transactions: {count:,}")
        print(f"Fraud cases: {fraud:,}")

        if count:
            print(
                "Fraud rate:",
                f"{fraud / count * 100:.5f}%",
            )

    print("\nSAVED DATASETS")

    print(
        f"Training sample: {len(train_output):,}",
        f"-> {TRAIN_OUTPUT}",
    )

    print(f"Validation: -> {VALIDATION_OUTPUT}")
    print(f"Test: -> {TEST_OUTPUT}")

    print("\nFeatures: amount_log, transaction_hour")
    print("Labels retained separately for evaluation.")
    print("Training sample uses deterministic random priorities.")
    print("Validation and test retain all valid transactions.")


if __name__ == "__main__":
    prepare_data()
