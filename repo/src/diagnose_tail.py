# src/diagnose_tail.py
import pandas as pd, numpy as np, pickle
from features_v2_mtf_only import build_extended_features_mtf_only
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target

with open("models/lgb_lb15.pkl", "rb") as f:
    bundle = pickle.load(f)

df_hold = pd.read_parquet("data/raw_hist/eurusd_5m_holdout.parquet")
df = build_extended_features_mtf_only(df_hold)
df = attach_labels(df, triple_barrier_next_bar(df, horizon=18, tp_mult=2.0, sl_mult=2.0))

lb = bundle["lookback"]
hi = df["high"].rolling(lb).max().shift(1)
lo = df["low"].rolling(lb).min().shift(1)
df["primary_direction"] = 0
df.loc[df["close"] > hi, "primary_direction"] = 1
df.loc[df["close"] < lo, "primary_direction"] = -1
df = build_meta_target(df)

signals = df[df["primary_direction"].isin([-1, 1])].copy()
signals["meta_p"] = bundle["model"].predict(signals[bundle["features"]])

print("=== Detailed analysis of p >= 0.55 ===")
sub = signals[(signals["meta_p"] >= 0.55) & (signals["meta_target"].notna())].copy()
print(f"n with p>=0.55 (labeled only): {len(sub)}")
print(f"meta_target mean (success rate): {sub['meta_target'].mean():.3f}")
print(f"\nmeta_p distribution:")
print(sub["meta_p"].describe())

print(f"\n=== Break down by 0.05 bins ===")
for lo_, hi_ in [(0.50,0.55), (0.55,0.58), (0.58,0.60), (0.60,0.65)]:
    b = signals[(signals["meta_p"] >= lo_) & (signals["meta_p"] < hi_)
                & (signals["meta_target"].notna())]
    if len(b) > 0:
        print(f"p ∈ [{lo_:.2f}, {hi_:.2f}): n={len(b):3d}  "
              f"success={b['meta_target'].mean():.3f}")

# Check if max_concurrent=1 is biased
print(f"\n=== max_concurrent=1 filter analysis ===")
sub_all = signals[(signals["meta_p"] >= 0.55)].sort_values("entry_time")
occupied = pd.Timestamp("1970-01-01", tz="UTC")
n_after_mc = 0
n_before_mc = len(sub_all)
for ts, row in sub_all.iterrows():
    if row["entry_time"] > occupied:
        n_after_mc += 1
        occupied = max(occupied, row["exit_time"])
print(f"before max_concurrent=1: {n_before_mc}")
print(f"after max_concurrent=1:  {n_after_mc}")