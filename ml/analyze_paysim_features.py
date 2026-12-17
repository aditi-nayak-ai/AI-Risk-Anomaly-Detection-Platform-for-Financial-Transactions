
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "PS_20174392719_1491204439457_log.csv"
)

CHUNK_SIZE = 200_000

COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]


def analyze():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    type_stats = {}
    fraud_type_stats = {}
    total_rows = 0
    fraud_rows = 0

    amount_fraud = []
    amount_normal = []

    balance_errors_fraud = []
    balance_errors_normal = []

    for chunk in pd.read_csv(
        DATA_PATH,
        usecols=COLUMNS,
        chunksize=CHUNK_SIZE,
    ):
        total_rows += len(chunk)

        fraud = chunk["isFraud"].eq(1)
        fraud_rows += int(fraud.sum())

        counts = chunk["type"].value_counts()
        fraud_counts = chunk.loc[fraud, "type"].value_counts()

        for key, value in counts.items():
            type_stats[key] = type_stats.get(key, 0) + int(value)

        for key, value in fraud_counts.items():
            fraud_type_stats[key] = (
                fraud_type_stats.get(key, 0) + int(value)
            )

        amount_fraud.extend(
            chunk.loc[fraud, "amount"].head(10000).tolist()
        )
        amount_normal.extend(
            chunk.loc[~fraud, "amount"].head(10000).tolist()
        )

        origin_error = (
            chunk["oldbalanceOrg"]
            - chunk["newbalanceOrig"]
            - chunk["amount"]
        ).abs()

        destination_error = (
            chunk["newbalanceDest"]
            - chunk["oldbalanceDest"]
            - chunk["amount"]
        ).abs()

        balance_error = origin_error + destination_error

        balance_errors_fraud.extend(
            balance_error.loc[fraud].tolist()
        )
        balance_errors_normal.extend(
            balance_error.loc[~fraud].head(10000).tolist()
        )

    print("\nPAYSIM FEATURE ANALYSIS")
    print("=" * 55)

    print(f"Total transactions: {total_rows:,}")
    print(f"Fraud transactions: {fraud_rows:,}")
    print(f"Fraud percentage: {fraud_rows / total_rows * 100:.5f}%")

    print("\nTRANSACTION TYPE DISTRIBUTION")
    print(pd.Series(type_stats).sort_values(ascending=False))

    print("\nFRAUD BY TRANSACTION TYPE")
    print(pd.Series(fraud_type_stats).sort_values(ascending=False))

    print("\nAMOUNT DISTRIBUTION")
    print("Fraud:")
    print(pd.Series(amount_fraud).describe())

    print("\nNormal:")
    print(pd.Series(amount_normal).describe())

    print("\nBALANCE INCONSISTENCY")
    print("Fraud:")
    print(pd.Series(balance_errors_fraud).describe())

    print("\nNormal:")
    print(pd.Series(balance_errors_normal).describe())


if __name__ == "__main__":
    analyze()
