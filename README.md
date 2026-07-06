# Real Time Fraud Detection Pipeline

An end-to-end machine learning pipeline for detecting fraudulent credit card
transactions on a highly imbalanced dataset (0.17% fraud). The project covers
exploratory data analysis, temporal-aware feature engineering, class balancing
with SMOTE, and model evaluation using **AUC-PR** — the appropriate metric for
extreme class imbalance.

## Dataset

The [Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
(`data/creditcard.csv`):

- **284,807** transactions over a **48-hour** window, **492** fraud (0.173%)
- `Time` — seconds elapsed from the first transaction
- `V1`–`V28` — anonymised PCA components
- `Amount` — transaction amount
- `Class` — target (0 = legit, 1 = fraud)

## Project Structure

```
fraud_detection/
├── data/
│   └── creditcard.csv            # raw dataset
├── src/
│   ├── eda.py                    # exploratory data analysis
│   ├── feature_engineering.py    # feature engineering + temporal split + SMOTE
│   ├── evaluate_auc_pr.py        # 3-model AUC-PR comparison
│   ├── train_xgboost.py          # train + persist the XGBoost model
│   ├── test_xgboost.py           # score the saved model on the test set
│   ├── api.py                    # FastAPI real-time scoring service
│   └── kafka_producer.py         # streams test transactions into Kafka
├── docker/
│   └── flink-consumer/           # PyFlink job: Kafka -> FastAPI -> Kafka
│       ├── Dockerfile
│       └── consumer_job.py
├── docker-compose.yml            # Kafka (KRaft) + Flink consumer stack
├── processed/                    # generated: train.csv, val.csv, test.csv
├── models/                       # generated: xgboost_model.json + metadata
├── plots/                        # generated: EDA + evaluation figures
├── requirements.txt
└── README.md
```

## Setup

```bash
# create and activate a local virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell/CMD)
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

## Usage

Run each stage **from the project root** (scripts use paths relative to the root):

```bash
python src/eda.py                  # 1. exploratory analysis  -> plots/
python src/feature_engineering.py  # 2. features + splits      -> processed/
python src/evaluate_auc_pr.py      # 3. 3-model comparison     -> plots/
python src/train_xgboost.py        # 4. train + save XGBoost   -> models/
python src/test_xgboost.py         # 5. final test evaluation  -> plots/
uvicorn src.api:app --reload       # 6. real-time scoring API  -> http://127.0.0.1:8000/docs
```

Streaming pipeline (requires Docker Desktop and the API running on the host):

```bash
docker compose up -d --build                          # Kafka broker + Flink consumer
uvicorn src.api:app --host 0.0.0.0 --port 8000        # scoring API (host)
python src/kafka_producer.py --limit 1000 --rate 50   # stream test data -> 'transactions'
docker logs -f fraud-flink-consumer                   # watch scored events
# results are also written to the 'predictions' topic
```

---

## Progress So Far

### 1. Exploratory Data Analysis — `src/eda.py`

Five-step EDA, all figures saved to `plots/`:

| Step | Finding |
|------|---------|
| Basic shape & types | 284,807 rows × 31 cols, **zero nulls**, all float64 except `Class` |
| Class imbalance | 492 fraud vs 284,315 legit — **1 fraud per 578** transactions |
| Amount analysis | Fraud median **\$9.25** vs legit \$22; distributions differ (Mann-Whitney p ≈ 8.6e-6) |
| Time analysis | Data spans exactly **48 h**; fraud peaks around **hour 19** |
| V1–V28 overview | Most discriminative features: **V3, V14, V17, V12, V10** |

### 2. Feature Engineering & Splitting — `src/feature_engineering.py`

Three engineered features added:

- **`hour_of_day`** = `(Time % 86400) / 3600` — captures the daily cycle
- **`time_delta`** = gap in seconds since the previous transaction
- **`log_amount`** = `log1p(Amount)` — compresses the heavy right tail

**Temporal split** (sorted by `Time`, no shuffling — prevents leakage):

| Split | Rows | Time range | Fraud |
|-------|------|------------|-------|
| Train | 213,605 | 0 – 38.7 h | 398 (0.186%) |
| Val   | 42,721  | 38.7 – 43.8 h | 72 (0.169%) |
| Test  | 28,481  | 43.8 – 48.0 h | 22 (0.077%) |

Verified non-overlapping: `train.max < val.min < val.max < test.min`.

**SMOTE applied to the training set only** (val/test keep the natural imbalance
to reflect production): training fraud oversampled from 398 → 213,207 (1:1).
Outputs saved to `processed/train.csv`, `val.csv`, `test.csv`.

### 3. AUC-PR Evaluation — `src/evaluate_auc_pr.py`

Three baselines trained on the SMOTE'd set and scored on val/test. Decision
threshold tuned to maximise F1 on the validation set.

| Model | AUC-PR (Val) | AUC-PR (Test) | Fraud Precision (Test) | Fraud Recall (Test) |
|-------|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.8428 | 0.6483 | 0.762 | 0.727 |
| Random Forest | 0.8306 | 0.7186 | 0.800 | 0.727 |
| **XGBoost** | 0.8292 | **0.7409** | **0.842** | 0.727 |

Random baseline (test) ≈ 0.0008, so all models are well above chance.
**XGBoost generalises best** on the held-out future period (highest test AUC-PR
and precision). PR curves, an AUC-PR bar chart, and confusion matrices are saved
to `plots/auc_pr_evaluation.png`.

### 4. XGBoost Training — `src/train_xgboost.py`

XGBoost retrained on the SMOTE-balanced training set, using the validation set
for **early stopping** on AUC-PR (`scale_pos_weight=1` since SMOTE already
balanced the labels).

- **Best iteration:** 250 (of max 500) — early-stopped
- **Validation AUC-PR:** 0.8288
- **Decision threshold** (max-F1 on val): **0.9793**
- At that threshold: **98.2% precision / 76.4% recall** on fraud (55/72 caught, 1 false alarm)

Top features by gain importance: **V14 (0.62)**, V10, V12, V4, V17 — plus the
engineered `time_delta` and `hour_of_day` in the top 10, confirming they add
signal. Model and metadata persisted to `models/xgboost_model.json` and
`models/xgboost_meta.json`.

### 5. Final Test Evaluation — `src/test_xgboost.py`

Saved model loaded and scored **once** on the held-out test set (last 10% of
time, never seen in training) at the stored 0.9793 threshold.

| Metric | Value |
|--------|:---:|
| **AUC-PR** | **0.7370** |
| ROC-AUC | 0.9575 |
| Fraud precision | 0.889 |
| Fraud recall | 0.727 |

|                | Predicted Legit | Predicted Fraud |
|----------------|:---:|:---:|
| **True Legit** | 28,457 | 2 (false alarms) |
| **True Fraud** | 6 (missed) | 16 (caught) |

**16 of 22 frauds caught with only 2 false alarms.** The val→test AUC-PR drop
(0.829 → 0.737) is the expected, honest cost of the temporal split — the model
is judged on a future period it never observed. Result is consistent with the
comparison run (0.741) up to early-stopping differences. Plot saved to
`plots/xgboost_test_evaluation.png`.

### 6. Real-Time Scoring API — `src/api.py`

The saved model wrapped behind FastAPI (`uvicorn src.api:app --reload`):

- **`POST /predict`** — accepts raw transaction fields (`Time`, `V1`–`V28`,
  `Amount`, optional `prev_time`) and derives `hour_of_day`, `time_delta`,
  and `log_amount` server-side with the exact training formulas — no
  train/serve skew. Returns `fraud_probability`, `is_fraud`, and the threshold.
- **`GET /health`**, **`GET /`** — liveness and model info; **`GET /docs`** — Swagger UI.
- Model + decision threshold load once at startup from `models/`.
- Pydantic validation rejects malformed payloads with HTTP 422.

Live demo on 16 held-out transactions: **15/16 correct** (the one miss is a
known model false negative, consistent with 72.7% test recall) at a **median
latency of ~19 ms** per request.

### 7. Streaming Pipeline — Kafka + Flink on Docker

Real-time event flow wired with `docker-compose.yml`:

```
kafka_producer.py ──> Kafka topic         PyFlink job          FastAPI /predict
(test.csv rows)       'transactions' ──> (consumer_job.py) ──> (host, XGBoost)
                                              │
                                              v
                                        Kafka topic 'predictions'
```

- **Kafka** — single-node KRaft broker (`apache/kafka:3.8.1`), no ZooKeeper.
  Dual listeners: `localhost:9092` for host clients, `kafka:19092` inside the
  Docker network. Topics: `transactions` (3 partitions), `predictions`.
- **Producer** (`src/kafka_producer.py`) — streams `processed/test.csv` rows as
  JSON at a configurable rate (`--skip/--limit/--rate`), carrying `prev_time`
  so the API can derive `time_delta`, plus the true label for demo accuracy.
  Measured ~1,000 msg/s unthrottled.
- **Flink consumer** (`docker/flink-consumer/`) — PyFlink 1.20 job in a local
  mini-cluster container. Reads `transactions`, POSTs each event to the FastAPI
  service on the host (with retry for transient network failures), and sinks
  the enriched result to `predictions` (also visible via
  `docker logs fraud-flink-consumer`).

End-to-end demo: **6,000 transactions streamed through the full path with
zero errors after retries — every fraud decision identical to offline scoring**
(10/10 catchable frauds flagged ≥ 0.998, one known false negative, zero false
alarms).

## Next Steps

- Hyperparameter tuning (Optuna) for the tree models
- Threshold selection driven by business cost (cost of a missed fraud vs. a false alarm)
- Model explainability with SHAP on the top V-features
- Package the best model behind a real-time scoring API
