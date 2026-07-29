"""Feast feature definitions for the fraud detection model.

The feature view mirrors the model's training contract exactly: the 32 columns
listed in models/xgboost_meta.json, in that order. Materializing this view
pushes the features into Redis so the API can serve them by tx_id instead of
recomputing them per request.

Note: in this dataset V1-V28 are PCA components that arrive *with* the
transaction rather than historical per-customer aggregates (the data has no
customer key). The feature store therefore demonstrates the low-latency
serving path; it is not computing behavioural aggregates.
"""
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64

# Must match models/xgboost_meta.json -> "features".
FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["hour_of_day", "time_delta", "log_amount"]
)

transaction = Entity(
    name="transaction",
    join_keys=["tx_id"],
    description="A single card transaction, keyed by its row id in the test stream.",
)

transaction_source = FileSource(
    name="transaction_source",
    path="data/transactions.parquet",
    timestamp_field="event_timestamp",
)

transaction_features = FeatureView(
    name="transaction_features",
    entities=[transaction],
    ttl=timedelta(days=3650),
    schema=[Field(name=f, dtype=Float64) for f in FEATURES],
    source=transaction_source,
    online=True,
    description="Model-ready features for a transaction, served from Redis.",
)
