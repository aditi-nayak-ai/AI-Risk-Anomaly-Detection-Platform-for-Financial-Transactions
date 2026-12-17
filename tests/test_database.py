
from datetime import datetime
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from db import database as database_module
from db.database import Base, get_db
from db.models import Transaction


def create_test_database():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestSession = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    return engine, TestSession


def test_transactions_table_creation():
    engine, _ = create_test_database()

    try:
        assert inspect(engine).has_table("transactions")
    finally:
        engine.dispose()


def test_insert_and_retrieve_transaction():
    engine, TestSession = create_test_database()

    try:
        with TestSession() as db:
            transaction = Transaction(
                user_id=101,
                amount=2500.0,
                merchant="Amazon",
                country="IN",
                timestamp=datetime(2026, 12, 15, 10, 30),
                risk_score=-0.15,
                is_anomaly=False,
            )

            db.add(transaction)
            db.commit()
            db.refresh(transaction)

            saved_id = transaction.id

            result = db.query(Transaction).filter(
                Transaction.id == saved_id
            ).first()

            assert result is not None
            assert result.user_id == 101
            assert result.amount == 2500.0
            assert result.merchant == "Amazon"
    finally:
        engine.dispose()


def test_update_transaction():
    engine, TestSession = create_test_database()

    try:
        with TestSession() as db:
            transaction = Transaction(
                user_id=101,
                amount=2500.0,
                merchant="Amazon",
                country="IN",
                timestamp=datetime(2026, 12, 15, 10, 30),
            )

            db.add(transaction)
            db.commit()

            transaction.amount = 5000.0
            db.commit()

            result = db.query(Transaction).filter(
                Transaction.id == transaction.id
            ).first()

            assert result.amount == 5000.0
    finally:
        engine.dispose()


def test_delete_transaction():
    engine, TestSession = create_test_database()

    try:
        with TestSession() as db:
            transaction = Transaction(
                user_id=101,
                amount=2500.0,
                merchant="Amazon",
                country="IN",
                timestamp=datetime(2026, 12, 15, 10, 30),
            )

            db.add(transaction)
            db.commit()

            transaction_id = transaction.id

            db.delete(transaction)
            db.commit()

            result = db.query(Transaction).filter(
                Transaction.id == transaction_id
            ).first()

            assert result is None
    finally:
        engine.dispose()


def test_initialize_database_adds_event_id_to_existing_table(
    monkeypatch,
):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    CREATE TABLE transactions (
                        id INTEGER PRIMARY KEY,
                        user_id INTEGER NOT NULL,
                        amount FLOAT NOT NULL,
                        merchant VARCHAR NOT NULL,
                        country VARCHAR NOT NULL,
                        timestamp DATETIME NOT NULL,
                        risk_score FLOAT,
                        is_anomaly BOOLEAN
                    )
                    """
                )
            )

            connection.execute(
                text(
                    """
                    INSERT INTO transactions (
                        user_id, amount, merchant, country, timestamp
                    )
                    VALUES (
                        101, 2500.0, 'Amazon', 'IN',
                        '2026-12-15 10:30:00'
                    )
                    """
                )
            )

        monkeypatch.setattr(database_module, "engine", engine)
        database_module.initialize_database()

        inspector = inspect(engine)

        columns = {
            column["name"]
            for column in inspector.get_columns("transactions")
        }

        assert "event_id" in columns

        indexes = inspector.get_indexes("transactions")

        event_id_index = next(
            index
            for index in indexes
            if index["name"] == "ix_transactions_event_id"
        )

        assert bool(event_id_index["unique"]) is True
        assert event_id_index["column_names"] == ["event_id"]

        with engine.connect() as connection:
            existing_record = connection.execute(
                text("SELECT user_id, amount FROM transactions")
            ).first()

        assert existing_record is not None
        assert existing_record.user_id == 101
        assert existing_record.amount == 2500.0

    finally:
        engine.dispose()


def test_initialize_database_migration_is_idempotent(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    CREATE TABLE transactions (
                        id INTEGER PRIMARY KEY,
                        user_id INTEGER NOT NULL,
                        amount FLOAT NOT NULL,
                        merchant VARCHAR NOT NULL,
                        country VARCHAR NOT NULL,
                        timestamp DATETIME NOT NULL
                    )
                    """
                )
            )

        monkeypatch.setattr(database_module, "engine", engine)

        database_module.initialize_database()
        database_module.initialize_database()

        columns = {
            column["name"]
            for column in inspect(engine).get_columns("transactions")
        }

        indexes = inspect(engine).get_indexes("transactions")

        assert "event_id" in columns

        assert sum(
            index["name"] == "ix_transactions_event_id"
            for index in indexes
        ) == 1

    finally:
        engine.dispose()


def test_get_db_yields_database_session(monkeypatch):
    mock_session = MagicMock()

    monkeypatch.setattr(
        "db.database.SessionLocal",
        lambda: mock_session,
    )

    generator = get_db()
    db = next(generator)

    assert db is mock_session
    mock_session.close.assert_not_called()

    generator.close()

    mock_session.close.assert_called_once()


def test_get_db_closes_session_after_completion(monkeypatch):
    mock_session = MagicMock()

    monkeypatch.setattr(
        "db.database.SessionLocal",
        lambda: mock_session,
    )

    generator = get_db()
    next(generator)
    generator.close()

    mock_session.close.assert_called_once()


def test_get_db_closes_session_after_exception(monkeypatch):
    mock_session = MagicMock()

    monkeypatch.setattr(
        "db.database.SessionLocal",
        lambda: mock_session,
    )

    generator = get_db()
    next(generator)

    with pytest.raises(
        RuntimeError,
        match="Simulated database error",
    ):
        generator.throw(
            RuntimeError("Simulated database error")
        )

    mock_session.close.assert_called_once()


def test_initialize_database_returns_when_table_missing(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    try:
        monkeypatch.setattr(database_module, "engine", engine)

        monkeypatch.setattr(
            Base.metadata,
            "create_all",
            lambda bind: None,
        )

        database_module.initialize_database()

        assert not inspect(engine).has_table("transactions")

    finally:
        engine.dispose()


def test_database_accepts_multiple_null_event_ids():
    engine, TestSession = create_test_database()

    try:
        with TestSession() as db:
            first = Transaction(
                event_id=None,
                user_id=101,
                amount=1000.0,
                timestamp=datetime(2026, 12, 15, 10, 30),
            )

            second = Transaction(
                event_id=None,
                user_id=102,
                amount=2000.0,
                timestamp=datetime(2026, 12, 15, 11, 30),
            )

            db.add_all([first, second])
            db.commit()

            assert db.query(Transaction).count() == 2

    finally:
        engine.dispose()


def test_database_rejects_duplicate_event_ids():
    engine, TestSession = create_test_database()

    try:
        with TestSession() as db:
            event_id = "550e8400-e29b-41d4-a716-446655440000"

            first = Transaction(
                event_id=event_id,
                user_id=101,
                amount=1000.0,
                timestamp=datetime(2026, 12, 15, 10, 30),
            )

            second = Transaction(
                event_id=event_id,
                user_id=102,
                amount=2000.0,
                timestamp=datetime(2026, 12, 15, 11, 30),
            )

            db.add(first)
            db.commit()

            db.add(second)

            with pytest.raises(IntegrityError):
                db.commit()

            db.rollback()

            assert db.query(Transaction).count() == 1

    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("user_id", "amount"),
    [
        (0, 1000.0),
        (-1, 1000.0),
        (101, 0.0),
        (101, -100.0),
    ],
)
def test_database_rejects_invalid_transaction_constraints(
    user_id,
    amount,
):
    engine, TestSession = create_test_database()

    try:
        with TestSession() as db:
            transaction = Transaction(
                user_id=user_id,
                amount=amount,
                timestamp=datetime(2026, 12, 15, 10, 30),
            )

            db.add(transaction)

            with pytest.raises(IntegrityError):
                db.commit()

            db.rollback()

            assert db.query(Transaction).count() == 0

    finally:
        engine.dispose()
