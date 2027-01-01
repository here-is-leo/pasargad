"""Feature importance + per-fold analysis."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from features_v2 import build_extended_features, select_features_v2
from labeling import triple_barrier_next_bar, attach_labels
from model import make_lgb

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

df_5m = pd.read_parquet(RAW_DIR / "eurusd_5m.parquet")
df = build_extended_features(df_5m)
labels = triple_barrier_next_bar(df, horizon=18, tp_mult=2.0, sl_mult=2.0)
df = attach_labels(df, labels)
feats = select_features_v2(df)

# Training on full data برای importance (فقط برای دیدن، نه ارزیابی)
df_bin = df[df["label"].isin([0, 1])]
params, rounds = make_lgb({"num_leaves": 7, "max_depth": 3})
dtrain = lgb.Dataset(df_bin[feats], label=df_bin["label"])
model = lgb.train(params, dtrain, num_boost_round=rounds)

imp = pd.DataFrame({
    "feature": feats,
    "gain": model.feature_importance("gain"),
    "split": model.feature_importance("split"),
}).sort_values("gain", ascending=False)

print("\n=== Top 30 features by gain ===")
print(imp.head(30).to_string(index=False))

print("\n=== Bottom 20 features by gain ===")
print(imp.tail(20).to_string(index=False))

# گروه‌بندی: base / mtf / cross
def group(name):
    if name.startswith("tf"): return "MTF"
    if name.startswith("x_"): return "CROSS"
    return "BASE"

imp["group"] = imp["feature"].apply(group)
print("\n=== Gain by group ===")
print(imp.groupby("group")["gain"].agg(["sum", "mean", "count"]))

# ذخیره
imp.to_csv(PROCESSED_DIR / "feature_importance_v3.csv", index=False)
print(f"\nsaved -> {PROCESSED_DIR / 'feature_importance_v3.csv'}")

# --- Per-fold: چه دورانی؟ ---
oof = pd.read_parquet(PROCESSED_DIR / "oof_eurusd_5m_v3.parquet")
print("\n=== Per-fold date ranges ===")
for f in sorted(oof["fold"].unique()):
    sub = oof[oof["fold"] == f]
    print(f"fold {f}: {sub.index.min()} -> {sub.index.max()} "
          f"({len(sub):,} rows, pos_rate={sub['label'].mean():.3f})")