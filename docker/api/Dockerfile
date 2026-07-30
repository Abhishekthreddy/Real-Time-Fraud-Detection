# FastAPI scoring service: XGBoost + SHAP explanations + Feast/Redis lookups.
# The same image also runs the Feast apply/materialize job (see docker-compose).
#
# 3.12: xgboost 3.3.0 (the training version) requires >=3.12.
# bookworm pinned: trixie-based slim images dropped some wheels feast needs.
#
# Dependencies are installed in four separate layers rather than one. A single
# ~2 GB layer is one long-lived HTTP PUT on `docker push` and kept dying
# mid-upload; several moderate layers upload reliably. Each layer strips its own
# caches/tests in the same RUN, since a later cleanup cannot shrink an earlier
# layer.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Shared cleanup: drop bundled test suites and bytecode caches.
ENV STRIP="find /usr/local/lib/python3.12/site-packages \
    \( -type d -a \( -name tests -o -name test -o -name __pycache__ \) \) \
    -prune -exec rm -rf {} + ; \
    find /usr/local/lib/python3.12/site-packages -name '*.pyc' -delete"

COPY docker/api/requirements-data.txt .
RUN pip install --no-cache-dir -r requirements-data.txt && sh -c "$STRIP"

COPY docker/api/requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt && sh -c "$STRIP"

COPY docker/api/requirements-shap.txt .
RUN pip install --no-cache-dir -r requirements-shap.txt && sh -c "$STRIP"

COPY docker/api/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt && sh -c "$STRIP"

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
