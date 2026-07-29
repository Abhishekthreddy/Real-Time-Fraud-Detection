# FastAPI scoring service: XGBoost + SHAP explanations + Feast/Redis lookups.
# The same image also runs the Feast apply/materialize job (see docker-compose).
# 3.12: xgboost 3.3.0 (the training version) requires >=3.12.
# bookworm pinned: trixie-based slim images dropped some wheels feast needs.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY docker/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models/ models/
COPY feature_repo/ feature_repo/
COPY src/api.py src/api.py

ENV MODEL_PATH=/app/models/xgboost_model.json \
    META_PATH=/app/models/xgboost_meta.json \
    FEAST_REPO_PATH=/app/feature_repo

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=40s --retries=6 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
