"""Validated request bodies. Timestamps represent local time in the synthetic dataset."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    restaurant_id: int = Field(ge=1, strict=True)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, strict=True)
    order_value_inr: float = Field(ge=0)
    distance_km: float | None = Field(default=None, ge=0)
    prep_time_min: float | None = Field(default=None, ge=0)
    rider_load: float | None = Field(default=None, ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def local_timestamp(cls, value):
        if value.tzinfo is not None:
            raise ValueError("Use a timezone-naive local order time as in training data")
        return value


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
