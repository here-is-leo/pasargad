"""آیا meta-model بهتر از خود primary است؟"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path

from features import build_features as build_base_features
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target, train_meta_walk_forward
from backtest import backtest_meta

DATA_4H = Path("data/raw_hist_old/eurusd_4h_old.parquet")


def add_mtf_4h_features(df_4h):
    df = build_base_features(df_4h)
    def resample_htf(tf_min):
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        return df_4h.resample(f"{tf_min}min", label="left",
                              closed="left").agg(agg).dropna()
    for tf_min, prefix in [(720, "tf12h"), (1440, "tf1d"), (2880, "tf2d")]:
        htf = resample_htf(tf_min)
        if len(htf) < 20: continue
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


def primary_breakout(df, lookback=10):
    hi = df["high"].rolling(lookback).max().shift(1)
    lo = df["low"].rolling(lookback).min().shift(1)
    out = pd.Series(0, index=df.index)
    out[df["close"] > hi] = 1
    out[df["close"] < lo] = -1
    return out


def backtest_raw_primary(sig, cost_bps=1.5):
    """همه‌ی سیگنال‌های breakout — بدون فیلتر meta."""
    d = sig[sig["entry_time"].notna() & sig["exit_time"].notna()]
    d = d[~d["ambiguous"].fillna(False).astype(bool)]
    d = d.sort_values("entry_time")

    cost = cost_bps / 10000.0
    trades = []
    occupied = pd.Timestamp("1970-01-01", tz="UTC")
    for _, row in d.iterrows():
        if row["entry_time"] <= occupied:
            continue
        direction = int(row["primary_direction"])
        entry, exit_ = row["entry_price"], row["exit_price"]
        gross = (exit_ - entry) / entry if direction == 1 else (entry - exit_) / entry
        trades.append({"gross": gross, "net": gross - cost,
                       "label": row["label"]})
        occupied = max(occupied, row["exit_time"])

    if not trades:
        return {"n": 0}
    t = pd.DataFrame(trades)
    w = t["net"] > 0
    gl = abs(t.loc[~w, "net"].sum())
    pf = t.loc[w, "net"].sum() / gl if gl > 0 else 999.0
    return {
        "n": len(t), "win": float(w.mean()),
        "gross": float(t["gross"].mean()),
        "net": float(t["net"].mean()),
        "pf": float(pf),
    }


def main():
    df_4h = pd.read_parquet(DATA_4H)
    df = add_mtf_4h_features(df_4h)
    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)

    df["primary_direction"] = primary_breakout(df, lookback=10)
    df = build_meta_target(df)

    sig = df[df["primary_direction"].isin([-1, 1])].copy()

    print("="*72)
    print("BASELINE: همه‌ی breakout ها بدون فیلتر meta")
    print("="*72)
    r_raw = backtest_raw_primary(sig, cost_bps=1.5)
    print(f"n={r_raw['n']}  win={r_raw['win']:.3f}  "
          f"gross={r_raw['gross']:+.6f}  net={r_raw['net']:+.6f}  "
          f"PF={r_raw['pf']:.3f}")

    print("\n" + "="*72)
    print("META-FILTERED: فقط سیگنال‌های p≥threshold")
    print("="*72)
    feats = [c for c in df.columns
             if c not in {"open","high","low","close","volume",
                          "label","exit_idx","ret_at_exit",
                          "entry_price","exit_price","entry_time","exit_time",
                          "elapsed_minutes","ambiguous","gap_through_stop",
                          "gap_through_tp","primary_direction","meta_target",
                          "meta_p","fold"}
             and np.issubdtype(df[c].dtype, np.number)]

    oof = train_meta_walk_forward(df, feats, n_folds=5, embargo=20)

    print(f"\n{'thr':>5} {'n':>6} {'win':>6} {'gross':>10} {'net':>10} {'PF':>7}")
    print(f"{'raw':>5} {r_raw['n']:>6d} {r_raw['win']:>6.3f} "
          f"{r_raw['gross']:>+10.6f} {r_raw['net']:>+10.6f} {r_raw['pf']:>7.3f}")
    for thr in [0.50, 0.55, 0.60, 0.65, 0.70]:
        r = backtest_meta(oof, threshold=thr)
        if r.get("n_trades", 0) > 0:
            print(f"{thr:>5.2f} {r['n_trades']:>6d} {r['win_rate']:>6.3f} "
                  f"{r['gross_avg']:>+10.6f} {r['net_avg']:>+10.6f} "
                  f"{r['profit_factor']:>7.3f}")


if __name__ == "__main__":
    main()