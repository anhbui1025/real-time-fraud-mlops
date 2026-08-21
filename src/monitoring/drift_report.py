from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from src.shared.features import FEATURE_COLUMNS, build_features

ROOT = Path(__file__).resolve().parents[2]


def generate_report(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> Path:
    reference_df = reference_df[FEATURE_COLUMNS]
    current_df = current_df[FEATURE_COLUMNS]
    definition = DataDefinition(numerical_columns=FEATURE_COLUMNS)
    report = Report([DataDriftPreset()])
    snapshot = report.run(
        Dataset.from_pandas(reference_df, data_definition=definition),
        Dataset.from_pandas(current_df, data_definition=definition),
    )
    output = ROOT / "artifacts/drift_report.html"
    output.parent.mkdir(exist_ok=True)
    snapshot.save_html(str(output))
    return output


def main() -> None:
    df = pd.read_parquet(ROOT / "data/transactions.parquet")
    featured = build_features(df, ["QuickCash", "GlobalDigital", "FastMoneyX"])
    split = int(len(featured) * 0.8)
    output = generate_report(featured.iloc[:split], featured.iloc[split:])
    print(f"Drift report written to {output}")


if __name__ == "__main__":
    main()
