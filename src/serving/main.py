import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException

from src.shared.features import FEATURE_COLUMNS, build_features
from src.shared.schema import Prediction, Transaction

ROOT = Path(__file__).resolve().parents[2]
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", ROOT / "artifacts/fraud_model.joblib"))
    metadata_path = Path(os.getenv("MODEL_METADATA_PATH", ROOT / "artifacts/model_metadata.json"))
    state["model"] = joblib.load(model_path)
    state["metadata"] = json.loads(metadata_path.read_text())
    metrics_path = model_path.parent / "metrics.json"
    state["metrics"] = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    state["config"] = yaml.safe_load((ROOT / "config.yaml").read_text())
    yield
    state.clear()


app = FastAPI(title="Real-time Fraud Detection API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model/metrics")
def model_metrics() -> dict:
    """Expose the holdout metrics packaged with the deployed model."""
    return state.get("metrics", {})


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction) -> Prediction:
    if "model" not in state:
        raise HTTPException(503, "Model is not loaded")
    df = pd.DataFrame([transaction.model_dump()])
    df = build_features(df, state["config"]["features"]["high_risk_merchants"])
    probability = float(state["model"].predict_proba(df[FEATURE_COLUMNS])[:, 1][0])
    metadata = state["metadata"]
    return Prediction(
        transaction_id=transaction.transaction_id,
        fraud_probability=probability,
        prediction=int(probability >= metadata["threshold"]),
        model_version=metadata["model_version"],
    )
