"""تست نهایی: مدل 2000-2017 → داده‌ی 2024-2026."""
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import roc_auc_score

from features import build_features as build_base_features
from labeling import triple_barrier_next_bar, attach_labels
from primary_signals import primary_breakout
from meta_model import build_meta_target
from backtest import backtest_meta

HOLDOUT_5M = "data/raw_hist/eurusd_5m_hist.parquet"
MODEL_4H = "models/lgb_4h.pkl"


def resample_4h(df_5m):
    agg = {"open": "first", "high": "max",
           "low": "min", "close": "last", "volume": "sum"}
    out = df_5m.resample("4h", label="left", closed="left").agg(agg).dropna()
    out = out[out["high"] > out["low"]].sort_index()
    return out


def add_mtf_4h_features(df_4h):
    df = build_base_features(df_4h)
    def resample_htf(tf_min):
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        return df_4h.resample(f"{tf_min}min", label="left",
                              closed="left").agg(agg).dropna()
    for tf_min, prefix in [(720, "tf12h"), (1440, "tf1d"), (2880, "tf2d")]:
        htf = resample_htf(tf_min)
        if len(htf) < 20:
            continue
        log_c = np.log(htf["close"])
        feats = pd.DataFrame(index=htf.index)
        feats[f"{prefix}_ret_1"] = log_c.diff(1)
        feats[f"{prefix}_ret_3"] = log_c.diff(3)
        feats[f"{prefix}_vol_10"] = log_c.diff(1).rolling(10).std()
        ma10 = htf["close"].rolling(10).mean()
        feats[f"{prefix}_dist_ma_10"] = (htf["close"] - ma10) / ma10
        hi = htf["high"].rolling(10).max()
        lo = htf["low"].rolling(10).min()
        feats[f"{prefix}_range_pos"] = (htf["close"] - lo) / (hi - lo + 1e-12)
        feats = feats.shift(1).reindex(df.index, method="ffill")
        for c in feats.columns:
            df[c] = feats[c].values
    return df.dropna()


def main():
    with open(MODEL_4H, "rb") as f:
        bundle = pickle.load(f)
    print(f"loaded 4h model: trained_at={bundle['trained_at']}")
    print(f"  lookback={bundle['lookback']} threshold={bundle['threshold']}")
    print(f"  features={len(bundle['features'])}")

    print("\nLoading 2024-2026 5m...")
    df_5m = pd.read_parquet(HOLDOUT_5M)
    print(f"5m rows: {len(df_5m):,}, range: "
          f"{df_5m.index.min()} -> {df_5m.index.max()}")

    print("\nResampling to 4h...")
    df_4h = resample_4h(df_5m)
    print(f"4h rows: {len(df_4h):,}, range: "
          f"{df_4h.index.min()} -> {df_4h.index.max()}")

    print("\nBuilding MTF features...")
    df = add_mtf_4h_features(df_4h)
    print(f"after features: {len(df):,} rows, {df.shape[1]} cols")

    print("\nLabeling (tp=2.0, sl=2.0, h=12)...")
    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)

    df["primary_direction"] = primary_breakout(df, lookback=bundle["lookback"])
    df = build_meta_target(df)

    sig = df[df["primary_direction"].isin([-1, 1])].copy()
    print(f"\nsignals: {len(sig):,}")

    # پیش‌بینی با مدل 2000-2017
    feats = bundle["features"]
    sig["meta_p"] = bundle["model"].predict(sig[feats])

    labeled = sig[sig["meta_target"].notna()]
    if len(labeled) > 10:
        auc = roc_auc_score(labeled["meta_target"], labeled["meta_p"])
        print(f"\n*** HOLDOUT (2024-2026) AUC: {auc:.4f} "
              f"(n_labeled={len(labeled):,}) ***")

    print(f"\n{'thr':>5} {'n':>6} {'win':>6} {'gross':>10} "
          f"{'net':>10} {'PF':>7}")
    # baseline: همه بدون فیلتر (threshold=0 → همه‌ی سیگنال‌ها)
    r0 = backtest_meta(sig, threshold=0.0)  # همه
    print(f"{'raw':>5} {r0['n_trades']:>6d} {r0['win_rate']:>6.3f} "
          f"{r0['gross_avg']:>+10.6f} {r0['net_avg']:>+10.6f} "
          f"{r0['profit_factor']:>7.3f}")
    for thr in [0.50, 0.55, 0.60, 0.65, 0.70]:
        r = backtest_meta(sig, threshold=thr)
        if r["n_trades"] > 0:
            print(f"{thr:>5.2f} {r['n_trades']:>6d} {r['win_rate']:>6.3f} "
                  f"{r['gross_avg']:>+10.6f} {r['net_avg']:>+10.6f} "
                  f"{r['profit_factor']:>7.3f}")
        else:
            print(f"{thr:>5.2f} {r['n_trades']:>6d}      —          —          —      —")


if __name__ == "__main__":
    main()
    
