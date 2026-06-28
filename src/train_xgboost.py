import json
import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, classification_report

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
train = pd.read_csv("processed/train.csv")   # SMOTE-balanced
val   = pd.read_csv("processed/val.csv")      # natural imbalance, for early stopping

# Use engineered log_amount instead of raw Amount; keep everything else
FEATURES = [c for c in train.columns if c not in ("Class", "Amount")]

X_train, y_train = train[FEATURES].values, train["Class"].values
X_val,   y_val   = val[FEATURES].values,   val["Class"].values

print(f"Training features ({len(FEATURES)}): {FEATURES}")
print(f"Train: {X_train.shape}  fraud={int(y_train.sum()):,}")
print(f"Val  : {X_val.shape}    fraud={int(y_val.sum()):,}")

# ── Train ─────────────────────────────────────────────────────────────────────
# scale_pos_weight=1 because SMOTE already balanced the training labels.
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=1,
    eval_metric="aucpr",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1,
)

print("\nTraining XGBoost (early stopping on validation AUC-PR)...")
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

print(f"Best iteration : {model.best_iteration}")
print(f"Best val AUC-PR: {model.best_score:.4f}")

# ── Evaluate on validation ────────────────────────────────────────────────────
val_proba = model.predict_proba(X_val)[:, 1]
val_ap    = average_precision_score(y_val, val_proba)

prec, rec, thr = precision_recall_curve(y_val, val_proba)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
best_thr = float(thr[f1.argmax()])

val_pred = (val_proba >= best_thr).astype(int)
print(f"\nValidation AUC-PR : {val_ap:.4f}")
print(f"Best F1 threshold : {best_thr:.4f}")
print(classification_report(y_val, val_pred, digits=4))

# ── Feature importance (top 10) ───────────────────────────────────────────────
importances = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])
print("Top 10 features by gain importance:")
for name, imp in importances[:10]:
    print(f"  {name:12s} {imp:.4f}")

# ── Persist model + metadata ──────────────────────────────────────────────────
model_path = os.path.join(MODEL_DIR, "xgboost_model.json")
model.save_model(model_path)

meta = {
    "features": FEATURES,
    "best_iteration": int(model.best_iteration),
    "best_val_aucpr": float(val_ap),
    "decision_threshold": best_thr,
    "params": model.get_xgb_params(),
}
with open(os.path.join(MODEL_DIR, "xgboost_meta.json"), "w") as f:
    json.dump(meta, f, indent=2, default=str)

print(f"\nModel saved to     : {model_path}")
print(f"Metadata saved to  : {os.path.join(MODEL_DIR, 'xgboost_meta.json')}")
