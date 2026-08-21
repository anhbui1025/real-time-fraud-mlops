"""One feature contract used by both training and online inference."""
from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "amount",
    "transaction_hour",
    "is_night",
    "is_weekend",
    "merchant_risk",
    "location_risk",
]


def build_features(df: pd.DataFrame, high_risk_merchants: list[str]) -> pd.DataFrame:
    result = df.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True)
    result["transaction_hour"] = result["timestamp"].dt.hour
    result["is_night"] = result["transaction_hour"].between(0, 4).astype(int)
    result.loc[result["transaction_hour"] >= 22, "is_night"] = 1
    result["is_weekend"] = (result["timestamp"].dt.dayofweek >= 5).astype(int)
    result["merchant_risk"] = result["merchant"].isin(high_risk_merchants).astype(int)
    result["location_risk"] = result["location"].isin(["NG", "RU"]).astype(int)
    return result
