
import math
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: UUID | None = None

    user_id: int = Field(gt=0)
    amount: float = Field(gt=0, allow_inf_nan=False)
    merchant: str | None = Field(default=None, max_length=100)
    country: str | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        pattern=r"^[A-Z]{2}$",
    )
    timestamp: datetime

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Transaction amount must be finite.")
        return value

    @field_validator("merchant")
    @classmethod
    def validate_merchant(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Merchant cannot be empty.")
        return value
