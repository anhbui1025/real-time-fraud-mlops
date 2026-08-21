import pandas as pd

from src.shared.features import FEATURE_COLUMNS, build_features


def test_training_and_serving_feature_contract():
    df = pd.DataFrame([{
        "amount": 100.0, "timestamp": "2026-01-03T23:00:00Z", "merchant": "QuickCash", "location": "NG"
    }])
    result = build_features(df, ["QuickCash"])
    assert list(result[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert result.iloc[0]["is_night"] == 1
    assert result.iloc[0]["is_weekend"] == 1
    assert result.iloc[0]["merchant_risk"] == 1
    assert result.iloc[0]["location_risk"] == 1
