# src/holdout_eval.py
import pandas as pd
from sklearn.metrics import roc_auc_score
from features_v2_mtf_only import build_extended_features_mtf_only, select_features_v2_mtf_only
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target
from backtest import backtest_meta
import pickle

with open("models/lgb_lb15.pkl", "rb") as f:
    bundle = pickle.load(f)

df_hold = pd.read_parquet("data/raw_hist/eurusd_5m_holdout.parquet")
df = build_extended_features_mtf_only(df_hold)
labels = triple_barrier_next_bar(df, horizon=18, tp_mult=2.0, sl_mult=2.0)
df = attach_labels(df, labels)

# primary breakout LB=15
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
print(f"holdout AUC: {roc_auc_score(labeled['meta_target'], labeled['meta_p']):.4f}")
for thr in [0.50, 0.55, 0.60]:
    r = backtest_meta(signals, threshold=thr)
    print(f"thr={thr:.2f}: n={r['n_trades']} tout={r.get('n_timeout',0)} "
          f"win={r['win_rate']:.3f} gross={r['gross_avg']:+.6f} "
          f"net={r['net_avg']:+.6f} PF={r['profit_factor']:.3f}")