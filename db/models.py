
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    Integer,
    String,
)

from .database import Base


class Transaction(Base):
    __tablename__ = "transactions"

    __table_args__ = (
        CheckConstraint("user_id > 0", name="ck_transaction_user_id"),
        CheckConstraint("amount > 0", name="ck_transaction_amount"),
    )

    id = Column(Integer, primary_key=True, index=True)

    # Unique event identifier for idempotent transaction processing.
    # Nullable to preserve compatibility with existing database records.
    event_id = Column(String(36), nullable=True, unique=True, index=True)

    user_id = Column(Integer, nullable=False, index=True)

    amount = Column(Float, nullable=False)

    merchant = Column(String(100), nullable=True)

    country = Column(String(2), nullable=True)

    timestamp = Column(
        DateTime,
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )

    risk_score = Column(Float, nullable=True)

    is_anomaly = Column(
        Boolean,
        nullable=False,
        default=False,
    )
