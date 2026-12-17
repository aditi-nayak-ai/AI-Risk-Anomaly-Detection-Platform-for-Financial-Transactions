
import os

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./finance_ai.db",
)

connect_args = {}

if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}


engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


Base = declarative_base()


def initialize_database():
    """Create tables and safely add the event_id column if missing."""

    # Import models so SQLAlchemy registers their table definitions.
    from db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)

    if not inspector.has_table("transactions"):
        return

    columns = {
        column["name"]
        for column in inspector.get_columns("transactions")
    }

    if "event_id" not in columns:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE transactions "
                    "ADD COLUMN event_id VARCHAR(36)"
                )
            )

    # Unique index allows multiple NULL values for older records,
    # but prevents duplicate non-null event IDs.
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS "
                "ix_transactions_event_id "
                "ON transactions (event_id)"
            )
        )


def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
