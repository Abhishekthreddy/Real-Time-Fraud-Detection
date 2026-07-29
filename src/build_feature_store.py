"""Build the Feast offline source from the held-out test split.

Writes feature_repo/data/transactions.parquet with one row per transaction:
the 32 model features, the tx_id entity key, and a synthetic event_timestamp
derived from the dataset's Time column (anchored at BASE_DATE so the
materialization window is deterministic).

Run from the project root:
    python src/build_feature_store.py
"""
import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

BASE_DATE = datetime(2024, 1, 1, tzinfo=timezone.utc)
OUT_DIR = "feature_repo/data"
OUT_PATH = os.path.join(OUT_DIR, "transactions.parquet")

with open("models/xgboost_meta.json") as f:
    FEATURES = json.load(f)["features"]

os.makedirs(OUT_DIR, exist_ok=True)

test = pd.read_csv("processed/test.csv").sort_values("Time").reset_index(drop=True)

df = test[FEATURES].astype("float64").copy()
# tx_id must match the ids the Kafka producer emits (test.csv row order).
df.insert(0, "tx_id", test.index.astype("int64"))
df["event_timestamp"] = [BASE_DATE + timedelta(seconds=float(t)) for t in test["Time"]]
df["created"] = BASE_DATE

df.to_parquet(OUT_PATH, index=False)

print(f"Wrote {OUT_PATH}")
print(f"  rows     : {len(df):,}")
print(f"  features : {len(FEATURES)}")
print(f"  tx_id    : {df.tx_id.min()} .. {df.tx_id.max()}")
print(f"  events   : {df.event_timestamp.min()} .. {df.event_timestamp.max()}")
