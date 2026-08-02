"""Export real model output for the interactive explainer page."""
import json

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

meta = json.load(open("models/xgboost_meta.json"))
F = meta["features"]
THR = float(meta["decision_threshold"])

m = XGBClassifier()
m.load_model("models/xgboost_model.json")
ex = shap.TreeExplainer(m)

test = pd.read_csv("processed/test.csv").sort_values("Time").reset_index(drop=True)
X = test[F].values.astype(float)
y = test["Class"].values.astype(int)
proba = m.predict_proba(X)[:, 1]

print(f"scored {len(proba):,} transactions")

# ── 1. Exact threshold sweep table ───────────────────────────────────────────
# TP/FP counted exactly at each of ~320 log-spaced thresholds. Far smaller than
# shipping 28k probabilities, and exact at every point the slider can select.
grid = np.unique(
    np.concatenate([
        np.logspace(-6, 0, 300),
        np.array([THR]),
        np.linspace(0.9, 1.0, 20),
    ])
)
sweep = []
p_fraud = proba[y == 1]
p_legit = proba[y == 0]
for t in grid:
    sweep.append([
        float(f"{t:.8f}"),
        int((p_fraud >= t).sum()),
        int((p_legit >= t).sum()),
    ])
print(f"  sweep points: {len(sweep)}")

# ── 2. Individual examples with real SHAP ────────────────────────────────────
def shap_for(i):
    x = X[i : i + 1]
    sv = np.asarray(ex.shap_values(x)).reshape(-1)
    base = float(np.asarray(ex.expected_value).reshape(-1)[0])
    order = np.argsort(np.abs(sv))[::-1][:6]
    return base, [
        {"f": F[j], "v": round(float(x[0, j]), 3), "s": round(float(sv[j]), 4)}
        for j in order
    ]


pred = proba >= THR
idx_tp = np.where((y == 1) & pred)[0]
idx_fn = np.where((y == 1) & ~pred)[0]
idx_fp = np.where((y == 0) & pred)[0]
# "confident legit" and "near-miss legit" for contrast
idx_tn_low = np.where((y == 0) & (proba < 1e-5))[0]
idx_tn_high = np.where((y == 0) & (proba > 0.01) & ~pred)[0]

picks = (
    [(int(i), "caught_fraud") for i in idx_tp[:6]]
    + [(int(i), "missed_fraud") for i in idx_fn[:2]]
    + [(int(i), "false_alarm") for i in idx_fp[:2]]
    + [(int(i), "borderline_legit") for i in idx_tn_high[:2]]
    + [(int(i), "clear_legit") for i in idx_tn_low[:3]]
)

examples = []
for i, kind in picks:
    base, contribs = shap_for(i)
    examples.append(
        {
            "id": int(i),
            "kind": kind,
            "amount": round(float(test.loc[i, "Amount"]), 2),
            "hour": round(float(test.loc[i, "hour_of_day"]), 2),
            "p": float(f"{proba[i]:.8f}"),
            "label": int(y[i]),
            "base": round(base, 4),
            "contribs": contribs,
        }
    )

out = {
    "threshold": THR,
    "n_total": int(len(y)),
    "n_fraud": int(y.sum()),
    "sweep": sweep,
    "examples": examples,
    "feature_note": "V1-V28 are anonymised PCA components from the original dataset.",
}

path = "demo_data.json"
with open(path, "w") as f:
    json.dump(out, f, separators=(",", ":"))
import os

print(f"wrote {path} ({os.path.getsize(path)/1024:.0f} KB)")
print(f"  examples: {len(examples)}")
for e in examples[:3]:
    print(f"    {e['kind']:<16} id={e['id']:<6} P={e['p']:.6f} top={e['contribs'][0]['f']}")
