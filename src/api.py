"""Real-time fraud scoring API.

Wraps the trained XGBoost model (models/xgboost_model.json) behind FastAPI.
The client sends raw transaction fields; the server derives the engineered
features (hour_of_day, time_delta, log_amount) exactly as in training, then
returns a fraud probability and decision.

Run from the project root:
    uvicorn src.api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import json
import math
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from xgboost import XGBClassifier

MODEL_PATH = "models/xgboost_model.json"
META_PATH = "models/xgboost_meta.json"

# Loaded at startup into this dict.
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(META_PATH) as f:
        meta = json.load(f)
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    state["model"] = model
    state["features"] = meta["features"]
    state["threshold"] = float(meta["decision_threshold"])
    state["val_aucpr"] = float(meta["best_val_aucpr"])
    yield
    state.clear()


app = FastAPI(
    title="Real Time Fraud Detection API",
    description="Scores credit-card transactions for fraud using a trained XGBoost model.",
    version="1.0.0",
    lifespan=lifespan,
)


class Transaction(BaseModel):
    """Raw transaction fields. V1-V28 are the dataset's PCA components."""

    Time: float = Field(..., description="Seconds elapsed since the first transaction in the dataset.")
    Amount: float = Field(..., ge=0, description="Transaction amount.")
    prev_time: Optional[float] = Field(
        None,
        description="Time of the previous transaction (for time_delta). "
                    "If omitted, time_delta is treated as 0.",
    )
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "Time": 157000.0, "Amount": 9.25, "prev_time": 156995.0,
                "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V5": -0.34,
                "V6": 0.46, "V7": 0.24, "V8": 0.10, "V9": 0.36, "V10": 0.09,
                "V11": -0.55, "V12": -0.62, "V13": -0.99, "V14": -0.31, "V15": 1.47,
                "V16": -0.47, "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
                "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07, "V25": 0.13,
                "V26": -0.19, "V27": 0.13, "V28": -0.02,
            }
        }
    }


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


def _build_feature_vector(tx: Transaction) -> np.ndarray:
    """Assemble the 32 model features in the exact training order."""
    derived = {
        "hour_of_day": (tx.Time % 86400) / 3600,
        "time_delta": max(tx.Time - tx.prev_time, 0.0) if tx.prev_time is not None else 0.0,
        "log_amount": math.log1p(tx.Amount),
    }
    raw = tx.model_dump()
    row = []
    for feat in state["features"]:
        if feat in derived:
            row.append(derived[feat])
        else:
            row.append(raw[feat])
    return np.array(row, dtype=float).reshape(1, -1)


@app.get("/")
def root():
    return {
        "service": "Real Time Fraud Detection API",
        "model": "XGBoost",
        "validation_aucpr": state.get("val_aucpr"),
        "decision_threshold": state.get("threshold"),
        "endpoints": {"predict": "POST /predict", "health": "GET /health", "docs": "GET /docs"},
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    x = _build_feature_vector(tx)
    proba = float(state["model"].predict_proba(x)[0, 1])
    threshold = state["threshold"]
    return Prediction(
        fraud_probability=round(proba, 6),
        is_fraud=proba >= threshold,
        threshold=round(threshold, 6),
    )
