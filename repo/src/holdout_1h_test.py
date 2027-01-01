"""Holdout 1h test: model trained on 2000-2023 → test on 2024-2026."""
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import roc_auc_score

from mtf_features import add_mtf_1h_features
from labeling import triple_barrier_next_bar, attach_labels
from primary_signals import primary_breakout
from meta_model import build_meta_target
from backtest import backtest_meta

HOLDOUT_5M = "data/raw_hist/eurusd_5m_hist.parquet"
MODEL_1H = "models/lgb_1h.pkl"


def resample_1h(df_5m):
    agg = {"open": "first", "high": "max",
           "low": "min", "close": "last", "volume": "sum"}
    out = df_5m.resample("1h", label="left", closed="left").agg(agg).dropna()
    out = out[out["high"] > out["low"]].sort_index()
    return out


def main():
    with open(MODEL_1H, "rb") as f:
        bundle = pickle.load(f)
    print(f"loaded model: lookback={bundle['lookback']} "
          f"trained_at={bundle['trained_at']}")

    df_5m = pd.read_parquet(HOLDOUT_5M)
    print(f"5m: {len(df_5m):,} rows, {df_5m.index.min()} -> {df_5m.index.max()}")

    df_1h = resample_1h(df_5m)
    print(f"1h: {len(df_1h):,} rows")

    df = add_mtf_1h_features(df_1h)
    print(f"after features: {len(df):,} rows")

    labels = triple_barrier_next_bar(
        df, horizon=bundle["horizon"],
        tp_mult=bundle["tp_mult"], sl_mult=bundle["sl_mult"],
    )
    df = attach_labels(df, labels)
    df["primary_direction"] = primary_breakout(df, lookback=bundle["lookback"])
    df = build_meta_target(df)

    sig = df[df["primary_direction"].isin([-1, 1])].copy()
    print(f"signals: {len(sig):,}")

    sig["meta_p"] = bundle["model"].predict(sig[bundle["features"]])

    labeled = sig[sig["meta_target"].notna()]
    if len(labeled) > 10:
        auc = roc_auc_score(labeled["meta_target"], labeled["meta_p"])
        print(f"\n*** HOLDOUT 2024-2026 AUC: {auc:.4f} "
              f"(n={len(labeled):,}) ***")

    print(f"\n{'thr':>5} {'n':>6} {'win':>6} {'gross':>10} "
          f"{'net':>10} {'PF':>7}")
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
