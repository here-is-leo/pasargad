# src/calibration_check.py
import pandas as pd, numpy as np, pickle
from sklearn.calibration import calibration_curve
from features_v2_mtf_only import build_extended_features_mtf_only, select_features_v2_mtf_only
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
labeled = signals[signals["meta_target"].notna()]

# Reliability diagram
prob_true, prob_pred = calibration_curve(
    labeled["meta_target"], labeled["meta_p"], n_bins=10
)
for pt, pp in zip(prob_true, prob_pred):
    print(f"predicted {pp:.3f} → actual {pt:.3f}")

# Distribution
print(f"\nmeta_p mean={labeled['meta_p'].mean():.3f} "
      f"median={labeled['meta_p'].median():.3f} "
      f"p90={labeled['meta_p'].quantile(0.9):.3f} "
      f"max={labeled['meta_p'].max():.3f}")
print(f"actual success rate: {labeled['meta_target'].mean():.3f}")
print(f"n labeled: {len(labeled)}")