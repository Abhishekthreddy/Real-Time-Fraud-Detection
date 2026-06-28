import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# ── Load saved model + metadata ───────────────────────────────────────────────
with open("models/xgboost_meta.json") as f:
    meta = json.load(f)

FEATURES  = meta["features"]
THRESHOLD = meta["decision_threshold"]

model = XGBClassifier()
model.load_model("models/xgboost_model.json")
print(f"Loaded model (best_iteration={meta['best_iteration']}, "
      f"val AUC-PR={meta['best_val_aucpr']:.4f}, threshold={THRESHOLD:.4f})")

# ── Load held-out test set ────────────────────────────────────────────────────
test = pd.read_csv("processed/test.csv")
X_test, y_test = test[FEATURES].values, test["Class"].values
print(f"Test set: {X_test.shape}  fraud={int(y_test.sum())} / {len(y_test):,} "
      f"({y_test.mean()*100:.3f}%)")

# ── Score ─────────────────────────────────────────────────────────────────────
test_proba = model.predict_proba(X_test)[:, 1]
test_pred  = (test_proba >= THRESHOLD).astype(int)

test_ap  = average_precision_score(y_test, test_proba)
test_roc = roc_auc_score(y_test, test_proba)

print("\n" + "=" * 55)
print("FINAL TEST RESULTS (held-out, never seen in training)")
print("=" * 55)
print(f"AUC-PR (average precision): {test_ap:.4f}")
print(f"ROC-AUC                   : {test_roc:.4f}")
print(f"Decision threshold        : {THRESHOLD:.4f}")
print(f"\nClassification report:\n{classification_report(y_test, test_pred, digits=4)}")

cm = confusion_matrix(y_test, test_pred)
tn, fp, fn, tp = cm.ravel()
print("Confusion matrix:")
print(f"  True Negatives (legit ok)   : {tn:,}")
print(f"  False Positives (false alarm): {fp:,}")
print(f"  False Negatives (missed fraud): {fn:,}")
print(f"  True Positives (caught fraud) : {tp:,}")
print(f"\n  Fraud caught   : {tp}/{tp+fn}  ({tp/(tp+fn)*100:.1f}% recall)")
print(f"  False alarms   : {fp}  (precision {tp/(tp+fp)*100:.1f}%)")

# ── Plot: PR curve + confusion matrix ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("XGBoost — Final Test Evaluation", fontweight="bold")

prec, rec, _ = precision_recall_curve(y_test, test_proba)
axes[0].plot(rec, prec, color="#EF5350", lw=2, label=f"XGBoost (AUC-PR={test_ap:.4f})")
baseline = y_test.mean()
axes[0].axhline(baseline, color="gray", ls="--", lw=1, label=f"Random baseline ({baseline:.4f})")
axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
axes[0].set_title("Precision-Recall Curve — Test")
axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
axes[0].legend()

im = axes[1].imshow(cm, cmap="Reds")
for r in range(2):
    for c in range(2):
        axes[1].text(c, r, f"{cm[r, c]:,}", ha="center", va="center",
                     color="white" if cm[r, c] > cm.max() / 2 else "black", fontsize=13)
axes[1].set_xticks([0, 1]); axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(["Pred Legit", "Pred Fraud"])
axes[1].set_yticklabels(["True Legit", "True Fraud"])
axes[1].set_title(f"Confusion Matrix — Test (thr={THRESHOLD:.3f})")

plt.tight_layout()
plt.savefig("plots/xgboost_test_evaluation.png", bbox_inches="tight")
plt.show()
print("\nPlot saved to plots/xgboost_test_evaluation.png")
