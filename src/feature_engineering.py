import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from collections import Counter

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/creditcard.csv")
print(f"Loaded {len(df):,} rows")

# ── Sort by Time (ensures temporal ordering) ──────────────────────────────────
df = df.sort_values("Time").reset_index(drop=True)

# ── Feature engineering ───────────────────────────────────────────────────────

# hour_of_day: which hour within a 24-h cycle the transaction fell on
df["hour_of_day"] = (df["Time"] % 86400) / 3600

# time_delta: seconds since the previous transaction (first row gets 0)
df["time_delta"] = df["Time"].diff().fillna(0).clip(lower=0)

# log_amount: log1p suppresses the heavy right tail of Amount
df["log_amount"] = np.log1p(df["Amount"])

print("New features added: hour_of_day, time_delta, log_amount")

# ── Temporal split — 75 / 15 / 10 by Time rank ───────────────────────────────
n = len(df)
train_end = int(n * 0.75)
val_end   = int(n * 0.90)

train_raw = df.iloc[:train_end].copy()
val       = df.iloc[train_end:val_end].copy()
test      = df.iloc[val_end:].copy()

print(f"\nSplit sizes (before SMOTE):")
print(f"  Train : {len(train_raw):,}  "
      f"(fraud: {train_raw['Class'].sum():,} / {train_raw['Class'].sum()/len(train_raw)*100:.3f}%)")
print(f"  Val   : {len(val):,}  "
      f"(fraud: {val['Class'].sum():,} / {val['Class'].sum()/len(val)*100:.3f}%)")
print(f"  Test  : {len(test):,}  "
      f"(fraud: {test['Class'].sum():,} / {test['Class'].sum()/len(test)*100:.3f}%)")

# ── SMOTE on training set only ────────────────────────────────────────────────
# Drop raw Amount and Time so the model sees only engineered versions,
# but keep them as columns in the saved files for reference.
feature_cols = [c for c in df.columns if c != "Class"]

X_train = train_raw[feature_cols].values
y_train = train_raw["Class"].values

print(f"\nClass distribution before SMOTE: {Counter(y_train)}")

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

print(f"Class distribution after SMOTE : {Counter(y_resampled)}")

train = pd.DataFrame(X_resampled, columns=feature_cols)
train["Class"] = y_resampled

# ── Save splits ───────────────────────────────────────────────────────────────
train.to_csv("processed/train.csv", index=False)
val.to_csv("processed/val.csv",     index=False)
test.to_csv("processed/test.csv",   index=False)

print(f"\nSaved to processed/")
print(f"  train.csv : {len(train):,} rows  (after SMOTE)")
print(f"  val.csv   : {len(val):,} rows")
print(f"  test.csv  : {len(test):,} rows")
print(f"  Columns   : {list(train.columns)}")
