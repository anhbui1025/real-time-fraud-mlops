import json
from pathlib import Path


def test_showcase_artifacts_are_present_and_consistent():
    root = Path(__file__).resolve().parents[1]
    metrics = json.loads((root / "artifacts/metrics.json").read_text())
    summary = json.loads((root / "data/dataset_summary.json").read_text())

    assert (root / "data/transactions.parquet").stat().st_size > 0
    assert (root / "artifacts/fraud_model.joblib").stat().st_size > 0
    assert metrics["dataset_rows"] == summary["rows"] == 50_000
    assert metrics["test_rows"] == 10_000
    assert sum(metrics["confusion_matrix"].values()) == metrics["test_rows"]

