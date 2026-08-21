"""Generate a reproducible, labeled transaction dataset for the demo."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def generate_dataset(rows: int = 50_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01", tz="UTC")
    timestamps = start + pd.to_timedelta(rng.integers(0, 90 * 24 * 3600, rows), unit="s")
    merchants = rng.choice(
        ["Amazon", "Walmart", "Target", "Starbucks", "Shell", "QuickCash", "GlobalDigital", "FastMoneyX"],
        rows, p=[0.22, 0.20, 0.14, 0.14, 0.13, 0.06, 0.06, 0.05],
    )
    locations = rng.choice(["US", "CA", "GB", "DE", "NG", "RU"], rows, p=[0.67, 0.10, 0.08, 0.06, 0.05, 0.04])
    amounts = np.round(rng.lognormal(mean=4.2, sigma=1.0, size=rows), 2)
    hours = pd.Series(timestamps).dt.hour.to_numpy()
    high_risk = np.isin(merchants, ["QuickCash", "GlobalDigital", "FastMoneyX"])
    foreign_risk = np.isin(locations, ["NG", "RU"])
    night = (hours < 5) | (hours >= 22)
    large = amounts > 500
    # A transparent synthetic risk mechanism: combinations of high-risk signals
    # are much more suspicious than any individual signal.
    logit = (-8.0 + 3.0 * high_risk + 3.0 * foreign_risk + 1.0 * night
             + 2.0 * large + 2.0 * (high_risk & foreign_risk))
    probability = 1 / (1 + np.exp(-logit))
    labels = (rng.random(rows) < probability).astype(int)
    df = pd.DataFrame({
        "transaction_id": [f"txn-{i:08d}" for i in range(rows)],
        "user_id": rng.integers(1000, 10_000, rows),
        "amount": amounts,
        "currency": "USD",
        "merchant": merchants,
        "timestamp": timestamps,
        "location": locations,
        "is_fraud": labels,
    }).sort_values("timestamp").reset_index(drop=True)
    return df


def main() -> None:
    output = ROOT / "data/transactions.parquet"
    output.parent.mkdir(exist_ok=True)
    df = generate_dataset()
    df.to_parquet(output, index=False)
    summary = {
        "rows": len(df), "fraud_count": int(df["is_fraud"].sum()),
        "fraud_rate_pct": round(float(df["is_fraud"].mean() * 100), 2),
        "date_min": str(df["timestamp"].min()), "date_max": str(df["timestamp"].max()),
    }
    pd.Series(summary).to_json(ROOT / "data/dataset_summary.json", indent=2)
    print(summary)


if __name__ == "__main__":
    main()
