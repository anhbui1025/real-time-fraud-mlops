from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    transaction_id: str
    user_id: int = Field(ge=1000, le=9999)
    amount: float = Field(gt=0, le=100_000)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    merchant: str
    timestamp: datetime
    location: str = Field(pattern=r"^[A-Z]{2}$")


class LabeledTransaction(Transaction):
    is_fraud: Literal[0, 1]


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    prediction: Literal[0, 1]
    model_version: str

