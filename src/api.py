"""Real-time fraud scoring API.

Serves the trained XGBoost model with three additions over a plain predictor:

* **SHAP explanations** — every prediction can return the feature contributions
  that drove it (TreeExplainer, log-odds space).
* **Feature store path** — `GET /predict/{tx_id}` reads precomputed features
  from Feast's Redis online store instead of computing them inline, so the two
  serving strategies can be compared side by side.
* **Prometheus metrics** — `/metrics` exposes prediction counts, fraud rate,
  latency, and feature-store hit/miss for the Grafana dashboard.

Run from the project root:
    uvicorn src.api:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import json
import math
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
import shap
from fastapi import FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from xgboost import XGBClassifier

MODEL_PATH = os.environ.get("MODEL_PATH", "models/xgboost_model.json")
META_PATH = os.environ.get("META_PATH", "models/xgboost_meta.json")
# Set to a Feast repo directory to enable the feature-store endpoint.
FEAST_REPO_PATH = os.environ.get("FEAST_REPO_PATH", "")
FEAST_FEATURE_VIEW = os.environ.get("FEAST_FEATURE_VIEW", "transaction_features")

state: dict = {}

# ── Prometheus metrics ───────────────────────────────────────────────────────
PREDICTIONS = Counter(
    "fraud_predictions_total", "Predictions served, by decision.", ["decision", "source"]
)
LATENCY = Histogram(
    "fraud_prediction_latency_seconds",
    "End-to-end scoring latency.",
    ["source"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
PROBABILITY = Histogram(
    "fraud_probability",
    "Distribution of predicted fraud probabilities.",
    buckets=(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
)
FEATURE_STORE_LOOKUPS = Counter(
    "fraud_feature_store_lookups_total", "Feast online-store lookups.", ["result"]
)
SHAP_LATENCY = Histogram(
    "fraud_shap_latency_seconds",
    "Time spent computing SHAP explanations.",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
MODEL_THRESHOLD = Gauge("fraud_model_threshold", "Active decision threshold.")
MODEL_INFO = Gauge(
    "fraud_model_info", "Model metadata (value is validation AUC-PR).", ["model", "features"]
)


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
    state["explainer"] = shap.TreeExplainer(model)

    MODEL_THRESHOLD.set(state["threshold"])
    MODEL_INFO.labels(model="xgboost", features=str(len(state["features"]))).set(
        state["val_aucpr"]
    )

    # Feature store is optional; the API works fully without it.
    state["store"] = None
    if FEAST_REPO_PATH:
        try:
            from feast import FeatureStore

            state["store"] = FeatureStore(repo_path=FEAST_REPO_PATH)
            print(f"Feast online store connected (repo={FEAST_REPO_PATH})")
        except Exception as e:  # noqa: BLE001 - degrade gracefully, report at /health
            state["store_error"] = str(e)
            print(f"Feast unavailable, /predict/{{tx_id}} disabled: {e}")

    yield
    state.clear()


app = FastAPI(
    title="Real Time Fraud Detection API",
    description=(
        "Scores credit-card transactions with a trained XGBoost model. "
        "Returns SHAP explanations and exposes Prometheus metrics. "
        "Features are computed inline (POST /predict) or read from the "
        "Feast/Redis online store (GET /predict/{tx_id})."
    ),
    version="2.0.0",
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


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float = Field(..., description="Contribution to the log-odds of fraud.")
    effect: str = Field(..., description="'increases_risk' or 'decreases_risk'.")


class Explanation(BaseModel):
    base_log_odds: float = Field(..., description="Model's average output before any feature.")
    output_log_odds: float = Field(..., description="base_log_odds + sum of all SHAP values.")
    top_features: List[FeatureContribution]


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    feature_source: str = Field(..., description="'inline' or 'feast_redis'.")
    explanation: Optional[Explanation] = None


def _derive(time_s: float, amount: float, prev_time: Optional[float]) -> dict:
    """Engineered features — must match src/feature_engineering.py exactly."""
    return {
        "hour_of_day": (time_s % 86400) / 3600,
        "time_delta": max(time_s - prev_time, 0.0) if prev_time is not None else 0.0,
        "log_amount": math.log1p(amount),
    }


def _vector_from_transaction(tx: Transaction) -> np.ndarray:
    """Assemble the model's features in training order from a request body."""
    derived = _derive(tx.Time, tx.Amount, tx.prev_time)
    raw = tx.model_dump()
    row = [derived.get(f, raw.get(f)) for f in state["features"]]
    return np.array(row, dtype=float).reshape(1, -1)


def _explain(x: np.ndarray, top_k: int) -> Explanation:
    """Per-prediction SHAP attribution in log-odds space."""
    t0 = time.perf_counter()
    shap_values = np.asarray(state["explainer"].shap_values(x)).reshape(-1)
    base = float(np.asarray(state["explainer"].expected_value).reshape(-1)[0])
    SHAP_LATENCY.observe(time.perf_counter() - t0)

    order = np.argsort(np.abs(shap_values))[::-1][:top_k]
    return Explanation(
        base_log_odds=round(base, 6),
        output_log_odds=round(base + float(shap_values.sum()), 6),
        top_features=[
            FeatureContribution(
                feature=state["features"][i],
                value=round(float(x[0, i]), 6),
                shap_value=round(float(shap_values[i]), 6),
                effect="increases_risk" if shap_values[i] > 0 else "decreases_risk",
            )
            for i in order
        ],
    )


def _score(x: np.ndarray, source: str, explain: bool, top_k: int) -> Prediction:
    t0 = time.perf_counter()
    proba = float(state["model"].predict_proba(x)[0, 1])
    threshold = state["threshold"]
    is_fraud = proba >= threshold

    explanation = _explain(x, top_k) if explain else None

    LATENCY.labels(source=source).observe(time.perf_counter() - t0)
    PREDICTIONS.labels(decision="fraud" if is_fraud else "legit", source=source).inc()
    PROBABILITY.observe(proba)

    return Prediction(
        fraud_probability=round(proba, 6),
        is_fraud=is_fraud,
        threshold=round(threshold, 6),
        feature_source=source,
        explanation=explanation,
    )


@app.get("/")
def root():
    return {
        "service": "Real Time Fraud Detection API",
        "version": "2.0.0",
        "model": "XGBoost",
        "validation_aucpr": state.get("val_aucpr"),
        "decision_threshold": state.get("threshold"),
        "feature_store": "connected" if state.get("store") else "disabled",
        "endpoints": {
            "predict_inline": "POST /predict",
            "predict_from_store": "GET /predict/{tx_id}",
            "health": "GET /health",
            "metrics": "GET /metrics",
            "docs": "GET /docs",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": "model" in state,
        "explainer_loaded": "explainer" in state,
        "feature_store": "connected" if state.get("store") else "disabled",
        "feature_store_error": state.get("store_error"),
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=Prediction)
def predict(
    tx: Transaction,
    explain: bool = Query(True, description="Include SHAP explanation."),
    top_k: int = Query(5, ge=1, le=32, description="Number of contributing features to return."),
):
    """Score a transaction, computing engineered features inline."""
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return _score(_vector_from_transaction(tx), "inline", explain, top_k)


@app.get("/predict/{tx_id}", response_model=Prediction)
def predict_from_store(
    tx_id: int,
    explain: bool = Query(True, description="Include SHAP explanation."),
    top_k: int = Query(5, ge=1, le=32, description="Number of contributing features to return."),
):
    """Score a transaction using features read from the Feast/Redis online store."""
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    store = state.get("store")
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=f"Feature store not configured. {state.get('store_error', '')}".strip(),
        )

    refs = [f"{FEAST_FEATURE_VIEW}:{f}" for f in state["features"]]
    try:
        rows = store.get_online_features(
            features=refs, entity_rows=[{"tx_id": tx_id}]
        ).to_dict()
    except Exception as e:  # noqa: BLE001 - surface as a 502 rather than crashing
        FEATURE_STORE_LOOKUPS.labels(result="error").inc()
        raise HTTPException(status_code=502, detail=f"Feature store lookup failed: {e}")

    values = [rows[f][0] for f in state["features"]]
    if any(v is None for v in values):
        FEATURE_STORE_LOOKUPS.labels(result="miss").inc()
        raise HTTPException(status_code=404, detail=f"No features materialized for tx_id={tx_id}.")

    FEATURE_STORE_LOOKUPS.labels(result="hit").inc()
    x = np.array(values, dtype=float).reshape(1, -1)
    return _score(x, "feast_redis", explain, top_k)
