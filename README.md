# Real Time Fraud Detection Pipeline

An end-to-end, production-shaped ML system for detecting fraudulent card
transactions in a stream — from exploratory analysis through a monitored,
containerized, explainable scoring service.

The dataset is severely imbalanced (**0.173% fraud**), so the whole pipeline is
built around that constraint: temporal splits to prevent leakage, SMOTE on the
training set only, **AUC-PR** rather than accuracy as the headline metric, and a
decision threshold tuned on validation data.

<p>
<img alt="Python" src="https://img.shields.io/badge/Python-3.12%2F3.14-3776AB?logo=python&logoColor=white">
<img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-3.3-EC4E20">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
<img alt="Kafka" src="https://img.shields.io/badge/Kafka-3.8-231F20?logo=apachekafka&logoColor=white">
<img alt="Flink" src="https://img.shields.io/badge/PyFlink-1.20-E6526F?logo=apacheflink&logoColor=white">
<img alt="Feast" src="https://img.shields.io/badge/Feast-0.65-FF6B6B">
<img alt="Redis" src="https://img.shields.io/badge/Redis-7.4-DC382D?logo=redis&logoColor=white">
<img alt="Prometheus" src="https://img.shields.io/badge/Prometheus-3.1-E6522C?logo=prometheus&logoColor=white">
<img alt="Grafana" src="https://img.shields.io/badge/Grafana-11.4-F46800?logo=grafana&logoColor=white">
<img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
</p>

### ▶ [Try the interactive demo](https://claude.ai/code/artifact/72cc2c77-323f-48fe-a447-c8a0c97cbb60)

A plain-language walkthrough that needs no setup and no code. Inspect real model
decisions one by one — including the frauds it missed — and drag the decision
threshold yourself to see the trade-off between catching fraud and blocking
honest customers.

Every figure on that page is genuine output from the trained model, exported
ahead of time (a browser cannot run a 250-tree XGBoost model). Regenerate it
with `python scripts/export_demo_data.py`.

---

## Architecture

```mermaid
flowchart LR
    CSV[("processed/<br/>test.csv")]:::data --> PROD["kafka_producer.py"]:::code
    PROD -->|"JSON, ~1000 msg/s"| T1[["Kafka topic<br/><b>transactions</b>"]]:::kafka
    T1 --> FLINK["PyFlink job<br/>consumer_job.py"]:::code
    FLINK <-->|"HTTP /predict"| API
    FLINK -->|"enriched result"| T2[["Kafka topic<br/><b>predictions</b>"]]:::kafka

    subgraph SERVING["FastAPI :8000"]
        API["XGBoost scorer<br/>+ SHAP explainer"]:::api
    end

    PQ[("transactions<br/>.parquet")]:::data -->|"feast materialize"| REDIS[("Redis<br/>online store")]:::store
    REDIS -->|"Feast lookup, 0.66 ms"| API

    API -->|"/metrics"| PROM["Prometheus :9090"]:::mon
    PROM --> GRAF["Grafana :3000<br/>dashboard"]:::mon

    classDef data fill:#e8f0fe,stroke:#4285f4,color:#000
    classDef code fill:#e6f4ea,stroke:#34a853,color:#000
    classDef kafka fill:#fce8e6,stroke:#ea4335,color:#000
    classDef api fill:#fef7e0,stroke:#fbbc04,color:#000
    classDef store fill:#f3e8fd,stroke:#a142f4,color:#000
    classDef mon fill:#e0f7fa,stroke:#00acc1,color:#000
```

**Flow:** the producer replays held-out test transactions into Kafka → a PyFlink
job consumes them and calls the scoring API → the API assembles features (inline
or from the Feast/Redis online store), scores with XGBoost, and attaches a SHAP
explanation → results land on a second Kafka topic while Prometheus scrapes the
API and Grafana renders the dashboard.

---

## Results

### Model

| Metric | Validation | Test (held-out future) |
|---|:---:|:---:|
| **AUC-PR** | 0.8288 | **0.7370** |
| ROC-AUC | — | 0.9575 |
| Fraud precision | 0.982 | 0.889 |
| Fraud recall | 0.764 | 0.727 |

On the test window the model catches **16 of 22 frauds with only 2 false alarms**
out of 28,481 transactions. Random baseline AUC-PR is 0.0008, so this is ~920×
better than chance.

The validation → test drop (0.829 → 0.737) is expected and honest: the split is
**temporal**, so the model is judged on a future period it never observed.

### Model selection

| Model | AUC-PR (Val) | AUC-PR (Test) |
|---|:---:|:---:|
| Logistic Regression | 0.8428 | 0.6483 |
| Random Forest | 0.8306 | 0.7186 |
| **XGBoost** | 0.8288 | **0.7370** |

XGBoost generalises best to the unseen future window despite a marginally lower
validation score.

XGBoost figures are for the saved, early-stopped model. The separate 300-tree comparison run in src/evaluate_auc_pr.py, shown in the comparison plot, scored 0.8292 validation and 0.7409 test.

### Pipeline (measured end-to-end)

| | |
|---|---|
| Streaming run | **4,000 / 4,000 transactions scored, 0 errors** |
| Accuracy on that run | 3,999 / 4,000 (8 of 9 frauds caught, 0 false alarms) |
| Producer throughput | ~1,000 msg/s |
| Scoring latency (p50 / p95) | 3.8 ms / 5.9 ms |
| SHAP overhead (p95) | 4.8 ms |
| Feast/Redis lookup | 0.66 ms for 32 features |
| Feature-store hit rate | 100% |

---

## Quick start

### Option A — pull prebuilt images (no build)

```bash
git clone https://github.com/Abhishekthreddy/Real-Time-Fraud-Detection.git
cd Real-Time-Fraud-Detection

docker compose pull           # fetch abhishekth741/fraud-api + fraud-flink-consumer
docker compose up -d --no-build
```

The images carry the trained model, the Feast repo, and the materialization
parquet, so no dataset or training run is needed to bring the stack up.
(`docker compose pull` is required — the services also declare `build:`, so a
plain `up` would rebuild from source instead of using Docker Hub.)

Published images:

| Image | Contents | Size |
|---|---|---|
| [`abhishekth741/fraud-api`](https://hub.docker.com/r/abhishekth741/fraud-api) | FastAPI + XGBoost + SHAP + Feast; also runs `feast materialize` | 1.3 GB |
| [`abhishekth741/fraud-flink-consumer`](https://hub.docker.com/r/abhishekth741/fraud-flink-consumer) | PyFlink 1.20 streaming job + Kafka connector | 1.6 GB |

Both are tagged `2.0.1` and `latest`. The remaining services (Kafka, Redis,
Prometheus, Grafana) use official upstream images.

### Option B — build from source

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt

# 1. Get data/creditcard.csv from Kaggle, then:
python src/feature_engineering.py    # engineered splits -> processed/
python src/train_xgboost.py          # trains + saves the model -> models/
python src/build_feature_store.py    # Feast offline parquet

docker compose up -d --build
```

Then:

| Service | URL |
|---|---|
| API docs (Swagger) | http://localhost:8000/docs |
| Grafana dashboard | http://localhost:3000 (anonymous access) |
| Prometheus | http://localhost:9090 |

### Drive traffic through the pipeline

```bash
python src/kafka_producer.py --skip 4000 --limit 4000 --rate 0
docker logs -f fraud-flink-consumer     # watch scored events stream by
```

The Grafana dashboard updates live: throughput, fraud rate, latency percentiles,
feature-store hit/miss, and SHAP cost.

---

## The API

```bash
# Inline feature computation
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{...}'

# Features served from the Feast/Redis online store
curl localhost:8000/predict/4730
```

```json
{
  "fraud_probability": 0.999599,
  "is_fraud": true,
  "threshold": 0.979299,
  "feature_source": "feast_redis",
  "explanation": {
    "base_log_odds": -0.0316,
    "output_log_odds": 7.8221,
    "top_features": [
      { "feature": "V14", "value": -6.066, "shap_value": 5.6429, "effect": "increases_risk" },
      { "feature": "V4",  "value":  5.804, "shap_value": 1.2281, "effect": "increases_risk" },
      { "feature": "V10", "value": -2.223, "shap_value": 1.2090, "effect": "increases_risk" }
    ]
  }
}
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score a transaction, deriving features inline |
| `GET /predict/{tx_id}` | Score using features read from Feast/Redis |
| `GET /metrics` | Prometheus exposition |
| `GET /health` | Model, explainer, and feature-store status |
| `GET /docs` | Swagger UI |

Both paths accept `?explain=false` to skip SHAP and `?top_k=N` to control how
many contributing features are returned. **Both produce byte-identical scores**
for the same transaction — verified — which is the point of routing features
through a single definition.

---

## Project structure

```
fraud_detection/
├── src/
│   ├── eda.py                    # 5-step exploratory analysis
│   ├── feature_engineering.py    # features + temporal split + SMOTE
│   ├── evaluate_auc_pr.py        # 3-model AUC-PR comparison
│   ├── train_xgboost.py          # train + persist the model
│   ├── test_xgboost.py           # held-out test evaluation
│   ├── build_feature_store.py    # Feast offline parquet
│   ├── api.py                    # FastAPI: scoring + SHAP + metrics
│   └── kafka_producer.py         # replays test data into Kafka
├── feature_repo/                 # Feast: entity, feature view, config
├── docker/
│   ├── api/                      # API image (also runs feast materialize)
│   ├── flink-consumer/           # PyFlink streaming job
│   ├── prometheus/               # scrape config
│   └── grafana/                  # provisioned datasource + dashboard
├── docker-compose.yml            # 7-service stack
├── Makefile                      # common tasks
├── models/                       # trained model + metadata
└── plots/                        # EDA + evaluation figures
```

---

## How it was built

<details>
<summary><b>1 · Exploratory analysis</b> — <code>src/eda.py</code></summary>

284,807 transactions, 31 columns, zero nulls.

| Step | Finding |
|---|---|
| Shape & types | 284,807 × 31, no missing values |
| Class imbalance | 492 fraud vs 284,315 legit — 1 per 578 |
| Amount | Fraud median **\$9.25** vs legit \$22 (Mann-Whitney p ≈ 8.6e-6) |
| Time | Exactly 48 h of data; fraud peaks near hour 19 |
| V1–V28 | Most discriminative: **V3, V14, V17, V12, V10** |

</details>

<details>
<summary><b>2 · Feature engineering &amp; temporal split</b> — <code>src/feature_engineering.py</code></summary>

Three engineered features:

- `hour_of_day` = `(Time % 86400) / 3600` — daily cycle
- `time_delta` — seconds since the previous transaction
- `log_amount` = `log1p(Amount)` — compresses a heavy right tail

Split by **time**, not randomly:

| Split | Rows | Window | Fraud |
|---|---|---|---|
| Train | 213,605 | 0 – 38.7 h | 398 (0.186%) |
| Val | 42,721 | 38.7 – 43.8 h | 72 (0.169%) |
| Test | 28,481 | 43.8 – 48.0 h | 22 (0.077%) |

Verified non-overlapping (`train.max < val.min < val.max < test.min`). **SMOTE is
applied to the training set only** (398 → 213,207 fraud); validation and test
keep the real imbalance so metrics reflect production.

</details>

<details>
<summary><b>3 · Training</b> — <code>src/train_xgboost.py</code></summary>

Early-stopped at iteration 250/500 on validation AUC-PR. `scale_pos_weight=1`
because SMOTE already balanced the labels. Decision threshold **0.9793** chosen
to maximise F1 on validation.

Top gain importance: **V14 (0.62)**, V10, V12, V4, V17 — with the engineered
`time_delta` and `hour_of_day` both in the top 10, confirming they carry signal.

</details>

<details>
<summary><b>4 · Streaming</b> — <code>docker/flink-consumer/</code></summary>

Single-node Kafka in **KRaft mode** (no ZooKeeper) with dual listeners:
`localhost:9092` for host clients, `kafka:19092` inside the compose network.

A PyFlink 1.20 job reads `transactions`, scores each event via the API, and
sinks enriched results to `predictions`. Running the API as a container on the
same Docker network (rather than on the host) removed the transient
`host.docker.internal` connection drops seen under burst load — error rate went
from 7/4000 to **0/4000**.

</details>

<details>
<summary><b>5 · Explainability, feature store, monitoring</b></summary>

**SHAP** — a `TreeExplainer` is built once at startup; each prediction returns
the top-k feature contributions in log-odds space. Verified correct:
`base_log_odds + Σ shap` passed through a sigmoid reproduces the model's
probability exactly.

**Feast + Redis** — the 32 model features are materialized into Redis keyed by
`tx_id` (28,481 keys), letting the API serve features by lookup instead of
recomputation. The feature view is defined from the same list stored in
`models/xgboost_meta.json`, so training and serving cannot drift.

**Prometheus + Grafana** — the API exports prediction counts by decision and
feature source, latency and SHAP histograms, feature-store hit/miss, and model
metadata. Grafana is provisioned from source (datasource + dashboard JSON), so
the dashboard exists on first boot with no manual setup.

</details>

---

## Design notes

**Why AUC-PR, not accuracy.** At 0.173% positives, a model predicting "never
fraud" scores 99.83% accuracy and is worthless. AUC-PR only rewards ranking
actual frauds highly.

**Why a temporal split.** Random splits leak the future into training and
inflate scores. Sorting by `Time` and slicing gives a pessimistic but honest
estimate — which is why the test AUC-PR (0.737) sits below validation (0.829).

**Where the feature store actually helps — measured.** The Redis lookup takes
**0.66 ms** for 32 features, while deriving them inline takes **0.0002 ms**. For
*these* features the store is not a latency win: `hour_of_day`, `time_delta`, and
`log_amount` are three arithmetic operations. Its real value here is
architectural — one definition shared by training and serving, and reuse across
models. A feature store pays for itself on latency when features are
*behavioural aggregates* ("card's average spend over 7 days") that cannot be
computed from the request alone; this dataset has no customer key, so those
can't be built from it.

**The missed fraud.** One \$1.00 fraud scores P=0.0002 and is missed on every
path — offline, API, and streaming alike. That consistency is the point: it is a
genuine model false negative, not serving skew.

**Image size — why `xgboost-cpu`.** The API image started at 2.5 GB, and
`docker push` kept dying mid-upload on a single ~2 GB layer. Two fixes: the
stock `xgboost` wheel drags in ~400 MB of NVIDIA CUDA libraries that CPU
inference never touches, so the build uses **`xgboost-cpu`** (identical API and
model format — predictions verified bit-identical); and dependencies install
across four `RUN` layers instead of one, so no single blob dominates the upload.
Result: **2.5 GB → 1.3 GB**, largest layer 246 MB, and the push completes.

---

## Next steps

- Hyperparameter tuning (Optuna) on the tree models
- Cost-based thresholding (price a missed fraud against a false alarm)
- Model-drift detection from the Prometheus probability histogram
- Kubernetes manifests and horizontal API scaling
