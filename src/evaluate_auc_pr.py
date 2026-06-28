import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# ── Load splits ───────────────────────────────────────────────────────────────
train = pd.read_csv("processed/train.csv")
val   = pd.read_csv("processed/val.csv")
test  = pd.read_csv("processed/test.csv")

# Drop raw Amount (log_amount is the engineered version); keep Time for reference
FEATURES = [c for c in train.columns if c not in ("Class", "Amount")]

X_train, y_train = train[FEATURES].values, train["Class"].values
X_val,   y_val   = val[FEATURES].values,   val["Class"].values
X_test,  y_test  = test[FEATURES].values,  test["Class"].values

print(f"Train : {X_train.shape}  fraud={y_train.sum():,}")
print(f"Val   : {X_val.shape}    fraud={y_val.sum():,}")
print(f"Test  : {X_test.shape}   fraud={y_test.sum():,}")

# ── Scale for LR ─────────────────────────────────────────────────────────────
scaler  = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_va_sc = scaler.transform(X_val)
X_te_sc = scaler.transform(X_test)

# ── Models ────────────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        True,   # uses scaled data
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, max_depth=12,
                               class_weight="balanced", random_state=42, n_jobs=-1),
        False,
    ),
    "XGBoost": (
        XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            # scale_pos_weight=1 because SMOTE already balanced training labels
            scale_pos_weight=1,
            eval_metric="aucpr", random_state=42, n_jobs=-1,
        ),
        False,
    ),
}

COLORS = {"Logistic Regression": "#5C6BC0", "Random Forest": "#26A69A", "XGBoost": "#EF5350"}

results = {}

for name, (model, use_scaled) in models.items():
    print(f"\n--- {name} ---")
    Xtr = X_tr_sc if use_scaled else X_train
    Xva = X_va_sc if use_scaled else X_val
    Xte = X_te_sc if use_scaled else X_test

    model.fit(Xtr, y_train)

    val_proba  = model.predict_proba(Xva)[:, 1]
    test_proba = model.predict_proba(Xte)[:, 1]

    val_ap  = average_precision_score(y_val,  val_proba)
    test_ap = average_precision_score(y_test, test_proba)

    # Find best threshold on val (maximises F1)
    prec_v, rec_v, thr_v = precision_recall_curve(y_val, val_proba)
    f1_v   = 2 * prec_v[:-1] * rec_v[:-1] / (prec_v[:-1] + rec_v[:-1] + 1e-9)
    best_thr = thr_v[f1_v.argmax()]

    val_pred  = (val_proba  >= best_thr).astype(int)
    test_pred = (test_proba >= best_thr).astype(int)

    prec_t, rec_t, _ = precision_recall_curve(y_test, test_proba)

    results[name] = {
        "val_ap":   val_ap,
        "test_ap":  test_ap,
        "val_prec_rec":  (prec_v, rec_v),
        "test_prec_rec": (prec_t, rec_t),
        "best_thr": best_thr,
        "val_pred":  val_pred,
        "test_pred": test_pred,
    }

    print(f"  AUC-PR  val : {val_ap:.4f}")
    print(f"  AUC-PR  test: {test_ap:.4f}")
    print(f"  Best threshold (val F1): {best_thr:.4f}")
    print(f"  Val  report:\n{classification_report(y_val,  val_pred,  digits=4)}")
    print(f"  Test report:\n{classification_report(y_test, test_pred, digits=4)}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)
fig.suptitle("AUC-PR Evaluation — Fraud Detection", fontsize=14, fontweight="bold")

# Row 0: PR curves (val)
ax_val = fig.add_subplot(gs[0, :2])
ax_val.set_title("Precision-Recall Curve — Validation set")
for name, r in results.items():
    prec, rec = r["val_prec_rec"]
    ax_val.plot(rec, prec, color=COLORS[name], lw=2,
                label=f"{name}  (AUC-PR={r['val_ap']:.4f})")
baseline_val = y_val.sum() / len(y_val)
ax_val.axhline(baseline_val, color="gray", linestyle="--", lw=1, label=f"Random baseline ({baseline_val:.4f})")
ax_val.set_xlabel("Recall")
ax_val.set_ylabel("Precision")
ax_val.legend(fontsize=9)
ax_val.set_xlim(0, 1); ax_val.set_ylim(0, 1.02)

# Row 0: PR curves (test)
ax_test = fig.add_subplot(gs[0, 2])
ax_test.set_title("Precision-Recall Curve — Test set")
for name, r in results.items():
    prec, rec = r["test_prec_rec"]
    ax_test.plot(rec, prec, color=COLORS[name], lw=2,
                 label=f"{name}  ({r['test_ap']:.4f})")
baseline_test = y_test.sum() / len(y_test)
ax_test.axhline(baseline_test, color="gray", linestyle="--", lw=1)
ax_test.set_xlabel("Recall")
ax_test.set_ylabel("Precision")
ax_test.legend(fontsize=8)
ax_test.set_xlim(0, 1); ax_test.set_ylim(0, 1.02)

# Row 1: AUC-PR bar chart + confusion matrices for best model
names_list = list(results.keys())
val_aps    = [results[n]["val_ap"]  for n in names_list]
test_aps   = [results[n]["test_ap"] for n in names_list]

ax_bar = fig.add_subplot(gs[1, 0])
x = np.arange(len(names_list))
w = 0.35
ax_bar.bar(x - w/2, val_aps,  width=w, label="Val",  color="#42A5F5", edgecolor="white")
ax_bar.bar(x + w/2, test_aps, width=w, label="Test", color="#AB47BC", edgecolor="white")
for i, (va, ta) in enumerate(zip(val_aps, test_aps)):
    ax_bar.text(i - w/2, va + 0.005, f"{va:.3f}", ha="center", fontsize=8)
    ax_bar.text(i + w/2, ta + 0.005, f"{ta:.3f}", ha="center", fontsize=8)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels([n.replace(" ", "\n") for n in names_list], fontsize=9)
ax_bar.set_ylabel("AUC-PR")
ax_bar.set_title("AUC-PR Summary")
ax_bar.set_ylim(0, 1.05)
ax_bar.legend()

# Best model by val AUC-PR
best_name = max(results, key=lambda n: results[n]["val_ap"])
best      = results[best_name]

for ax_idx, (split, y_true, y_pred) in enumerate([
    ("Val",  y_val,  best["val_pred"]),
    ("Test", y_test, best["test_pred"]),
], start=1):
    ax_cm = fig.add_subplot(gs[1, ax_idx])
    cm = confusion_matrix(y_true, y_pred)
    im = ax_cm.imshow(cm, cmap="Blues")
    for r in range(2):
        for c in range(2):
            ax_cm.text(c, r, f"{cm[r, c]:,}", ha="center", va="center",
                       color="white" if cm[r, c] > cm.max() / 2 else "black", fontsize=12)
    ax_cm.set_xticks([0, 1]); ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred Legit", "Pred Fraud"])
    ax_cm.set_yticklabels(["True Legit", "True Fraud"])
    ax_cm.set_title(f"{best_name}\nConfusion Matrix — {split}\n(thr={best['best_thr']:.3f})")

plt.savefig("plots/auc_pr_evaluation.png", bbox_inches="tight")
plt.show()

print(f"\nBest model: {best_name}")
print(f"  AUC-PR val={results[best_name]['val_ap']:.4f}  test={results[best_name]['test_ap']:.4f}")
print("Plot saved to plots/auc_pr_evaluation.png")
