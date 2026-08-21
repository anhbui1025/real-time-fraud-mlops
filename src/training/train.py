import json
import os
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from xgboost import XGBClassifier

try:
    import mlflow
    import mlflow.sklearn
except ImportError:  # Local validation can run without the tracking server/client.
    mlflow = None

from src.shared.features import FEATURE_COLUMNS, build_features

ROOT = Path(__file__).resolve().parents[2]


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train(data_path: str = "data/transactions.parquet") -> dict:
    config = load_config()
    df = pd.read_parquet(ROOT / data_path)
    featured = build_features(df, config["features"]["high_risk_merchants"])
    split = int(len(featured) * (1 - config["model"]["test_size"]))
    x_train, x_test = featured[FEATURE_COLUMNS].iloc[:split], featured[FEATURE_COLUMNS].iloc[split:]
    y_train, y_test = featured["is_fraud"].iloc[:split], featured["is_fraud"].iloc[split:]
    model = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        eval_metric="aucpr", random_state=config["model"]["random_state"],
    )
    if mlflow:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"]))
        mlflow.set_experiment(config["mlflow"]["experiment_name"])
        run_context = mlflow.start_run()
    else:
        from contextlib import nullcontext
        run_context = nullcontext(None)
    with run_context as run:
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
        threshold = float(thresholds[f1.argmax()]) if len(thresholds) else 0.5
        predictions = (probabilities >= threshold).astype(int)
        metrics = {
            "pr_auc": float(average_precision_score(y_test, probabilities)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "test_rows": int(len(y_test)),
            "test_fraud_cases": int(y_test.sum()),
        }
        if mlflow:
            mlflow.log_metrics(metrics)
            mlflow.log_params(model.get_params())
            mlflow.sklearn.log_model(model, "model")
        artifact_dir = ROOT / "artifacts"
        artifact_dir.mkdir(exist_ok=True)
        joblib.dump(model, artifact_dir / "fraud_model.joblib")
        model_version = run.info.run_id if run else "local-demo-v1"
        metadata = {"threshold": threshold, "model_version": model_version, "features": FEATURE_COLUMNS}
        (artifact_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
        tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
        report = {
            "dataset_rows": int(len(featured)), "training_rows": int(len(y_train)),
            **metrics, "threshold": threshold,
            "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                                 "false_negative": int(fn), "true_positive": int(tp)},
        }
        (artifact_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return {**metrics, **metadata}


if __name__ == "__main__":
    print(train())
