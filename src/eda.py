import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv("data/creditcard.csv")

# ─────────────────────────────────────────────
# STEP 1 — Basic shape & types
# ─────────────────────────────────────────────
print("=" * 55)
print("STEP 1: BASIC SHAPE & TYPES")
print("=" * 55)
print(f"Rows      : {df.shape[0]:,}")
print(f"Columns   : {df.shape[1]}")
print(f"Null cells: {df.isnull().sum().sum()}")
print(f"Dtypes    : {dict(df.dtypes.value_counts())}")
print("\nDescriptive stats (Amount, Time, Class):")
print(df[["Time", "Amount", "Class"]].describe().round(3).to_string())

# ─────────────────────────────────────────────
# STEP 2 — Class imbalance
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2: CLASS IMBALANCE")
print("=" * 55)
counts = df["Class"].value_counts()
fraud_pct = counts[1] / len(df) * 100
print(f"Legit (0) : {counts[0]:,}  ({100 - fraud_pct:.4f}%)")
print(f"Fraud (1) : {counts[1]:,}  ({fraud_pct:.4f}%)")
print(f"Imbalance ratio  : 1 fraud per {round(counts[0]/counts[1])} legit transactions")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Step 2 — Class Imbalance", fontweight="bold")

axes[0].bar(["Legit (0)", "Fraud (1)"], [counts[0], counts[1]],
            color=["#4C9BE8", "#E84C4C"], edgecolor="white", width=0.5)
axes[0].set_title("Transaction Counts")
axes[0].set_ylabel("Count")
for i, v in enumerate([counts[0], counts[1]]):
    axes[0].text(i, v + 500, f"{v:,}", ha="center", fontsize=10)

axes[1].pie([counts[0], counts[1]], labels=["Legit", "Fraud"],
            autopct="%1.3f%%", colors=["#4C9BE8", "#E84C4C"],
            startangle=90, wedgeprops={"edgecolor": "white"})
axes[1].set_title("Class Distribution")

plt.tight_layout()
plt.savefig("plots/step2_class_imbalance.png", bbox_inches="tight")
plt.show()

# ─────────────────────────────────────────────
# STEP 3 — Amount analysis
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 3: AMOUNT ANALYSIS")
print("=" * 55)
legit = df[df["Class"] == 0]["Amount"]
fraud = df[df["Class"] == 1]["Amount"]
print(f"Legit  — mean: ${legit.mean():.2f}  median: ${legit.median():.2f}  max: ${legit.max():.2f}")
print(f"Fraud  — mean: ${fraud.mean():.2f}  median: ${fraud.median():.2f}  max: ${fraud.max():.2f}")

stat, p = stats.mannwhitneyu(legit, fraud, alternative="two-sided")
print(f"Mann-Whitney U p-value: {p:.4e} ({'significant' if p < 0.05 else 'not significant'})")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("Step 3 — Amount Analysis", fontweight="bold")

# Log-scale histogram
axes[0].hist(legit.clip(upper=5000), bins=80, color="#4C9BE8", alpha=0.7, label="Legit", density=True)
axes[0].hist(fraud.clip(upper=5000), bins=80, color="#E84C4C", alpha=0.7, label="Fraud", density=True)
axes[0].set_title("Amount Distribution (clipped at $5k)")
axes[0].set_xlabel("Amount ($)")
axes[0].set_ylabel("Density")
axes[0].legend()

# Box plot
bp = axes[1].boxplot([legit.clip(upper=2000), fraud.clip(upper=2000)],
                     tick_labels=["Legit", "Fraud"], patch_artist=True,
                     medianprops=dict(color="black", linewidth=2))
bp["boxes"][0].set_facecolor("#4C9BE8")
bp["boxes"][1].set_facecolor("#E84C4C")
axes[1].set_title("Amount Box Plot (clipped at $2k)")
axes[1].set_ylabel("Amount ($)")

# Fraud amount histogram
axes[2].hist(fraud, bins=50, color="#E84C4C", edgecolor="white")
axes[2].set_title("Fraud Transaction Amounts")
axes[2].set_xlabel("Amount ($)")
axes[2].set_ylabel("Count")
axes[2].axvline(fraud.mean(), color="black", linestyle="--", label=f"Mean ${fraud.mean():.0f}")
axes[2].legend()

plt.tight_layout()
plt.savefig("plots/step3_amount_analysis.png", bbox_inches="tight")
plt.show()

# ─────────────────────────────────────────────
# STEP 4 — Time analysis
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 4: TIME ANALYSIS")
print("=" * 55)
df["Hour"] = (df["Time"] / 3600) % 24
time_range_h = df["Time"].max() / 3600
print(f"Time range  : {time_range_h:.1f} hours (~{time_range_h/24:.1f} days)")
print(f"Fraud by hour — peak hour: {df[df['Class']==1]['Hour'].value_counts().idxmax():.0f}h")

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
fig.suptitle("Step 4 — Time Analysis", fontweight="bold")

# Transaction density over time
axes[0].hist(df[df["Class"] == 0]["Time"] / 3600, bins=96, color="#4C9BE8", alpha=0.7, label="Legit", density=True)
axes[0].hist(df[df["Class"] == 1]["Time"] / 3600, bins=96, color="#E84C4C", alpha=0.9, label="Fraud", density=True)
axes[0].set_title("Transaction Density Over Time")
axes[0].set_xlabel("Hours from start")
axes[0].set_ylabel("Density")
axes[0].legend()

# Hourly fraud rate
hourly = df.groupby(df["Hour"].round(0))["Class"].agg(["sum", "count"])
hourly["rate"] = hourly["sum"] / hourly["count"] * 100
axes[1].bar(hourly.index, hourly["rate"], color="#E84C4C", alpha=0.85)
axes[1].set_title("Fraud Rate by Hour of Day (%)")
axes[1].set_xlabel("Hour")
axes[1].set_ylabel("Fraud rate (%)")

# Fraud count by hour
fraud_by_hour = df[df["Class"] == 1].groupby(df["Hour"].round(0)).size()
axes[2].bar(fraud_by_hour.index, fraud_by_hour.values, color="#E84C4C", alpha=0.85)
axes[2].set_title("Fraud Count by Hour of Day")
axes[2].set_xlabel("Hour")
axes[2].set_ylabel("Fraud transactions")

plt.tight_layout()
plt.savefig("plots/step4_time_analysis.png", bbox_inches="tight")
plt.show()

# ─────────────────────────────────────────────
# STEP 5 — V1–V28 overview
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 5: V1–V28 OVERVIEW")
print("=" * 55)

v_cols = [f"V{i}" for i in range(1, 29)]
legit_df = df[df["Class"] == 0][v_cols]
fraud_df = df[df["Class"] == 1][v_cols]

# Mean shift per feature
mean_diff = (fraud_df.mean() - legit_df.mean()).abs().sort_values(ascending=False)
print("Top 10 V features by mean shift (fraud vs legit):")
print(mean_diff.head(10).round(3).to_string())

# Heatmap: mean values per class
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Step 5 — V1–V28 Overview", fontweight="bold")

mean_by_class = df.groupby("Class")[v_cols].mean()
sns.heatmap(mean_by_class, cmap="coolwarm", center=0, ax=axes[0],
            linewidths=0.3, cbar_kws={"label": "Mean value"})
axes[0].set_title("Mean of V1–V28 by Class")
axes[0].set_yticklabels(["Legit", "Fraud"], rotation=0)

# Bar chart of mean absolute difference
axes[1].bar(mean_diff.index, mean_diff.values, color="#5C6BC0", edgecolor="white")
axes[1].set_title("|Mean(Fraud) − Mean(Legit)| per V Feature")
axes[1].set_xlabel("Feature")
axes[1].set_ylabel("Absolute mean difference")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("plots/step5_v_features_overview.png", bbox_inches="tight")
plt.show()

# ─────────────────────────────────────────────
# STEP 5b — KDE plots for top discriminating Vs
# ─────────────────────────────────────────────
top_features = mean_diff.head(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle("Step 5b — KDE: Top 8 V Features (Fraud vs Legit)", fontweight="bold")
axes = axes.flatten()

for i, feat in enumerate(top_features):
    legit_vals = df[df["Class"] == 0][feat]
    fraud_vals = df[df["Class"] == 1][feat]
    axes[i].hist(legit_vals, bins=60, density=True, color="#4C9BE8", alpha=0.5, label="Legit")
    axes[i].hist(fraud_vals, bins=60, density=True, color="#E84C4C", alpha=0.7, label="Fraud")
    axes[i].set_title(feat)
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Density")
    axes[i].legend(fontsize=8)

plt.tight_layout()
plt.savefig("plots/step5b_top_v_kde.png", bbox_inches="tight")
plt.show()

print("\nAll plots saved to plots/")
print("EDA complete")
