"""تشخیص: اثر max_concurrent و ATR filter در backtest."""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from features_v2_mtf_only import build_extended_features_mtf_only
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target

with open("models/lgb_lb15.pkl", "rb") as f:
    bundle = pickle.load(f)

def load_signals(path):
    df_raw = pd.read_parquet(path)
    df = build_extended_features_mtf_only(df_raw)
    df = attach_labels(df, triple_barrier_next_bar(df, horizon=18, tp_mult=2.0, sl_mult=2.0))
    lb = bundle["lookback"]
    hi = df["high"].rolling(lb).max().shift(1)
    lo = df["low"].rolling(lb).min().shift(1)
    df["primary_direction"] = 0
    df.loc[df["close"] > hi, "primary_direction"] = 1
    df.loc[df["close"] < lo, "primary_direction"] = -1
    df = build_meta_target(df)
    sig = df[df["primary_direction"].isin([-1, 1])].copy()
    sig["meta_p"] = bundle["model"].predict(sig[bundle["features"]])
    return sig


def backtest_variant(sig, threshold, max_conc, min_atr_bps):
    """نسخه‌ی پارامتری backtest."""
    d = sig.copy()
    d = d[d["meta_p"] >= threshold]
    d = d[d["entry_time"].notna() & d["exit_time"].notna()]
    if min_atr_bps > 0:
        d = d[d["atr_14_norm"] >= min_atr_bps / 10000.0]
    d = d.sort_values("entry_time")

    cost = 1.5 / 10000.0
    trades = []
    occupied_list = []   # لیست زمان‌های خروج

    for ts, row in d.iterrows():
        if max_conc > 0:
            active = sum(1 for t in occupied_list if t >= row["entry_time"])
            if active >= max_conc:
                continue
        direction = int(row["primary_direction"])
        entry = row["entry_price"]
        exit_ = row["exit_price"]
        gross = (exit_ - entry) / entry if direction == 1 else (entry - exit_) / entry
        net = gross - cost
        trades.append({"gross": gross, "net": net,
                       "exit_time": row["exit_time"],
                       "atr_norm": row["atr_14_norm"],
                       "label": row["label"] if pd.notna(row["label"]) else None})
        occupied_list.append(row["exit_time"])

    if not trades:
        return {"n": 0}
    t = pd.DataFrame(trades)
    wins = t["net"] > 0
    pf = (t.loc[wins, "net"].sum() / abs(t.loc[~wins, "net"].sum()) + 1e-9) if (~wins).any() else float("inf")
    return {
        "n": len(t),
        "win": wins.mean(),
        "gross": t["gross"].mean(),
        "net": t["net"].mean(),
        "pf": pf,
    }


print("Loading dev + holdout...")
sig_dev = load_signals("data/raw_hist/eurusd_5m_dev.parquet")
sig_hold = load_signals("data/raw_hist/eurusd_5m_holdout.parquet")

print("\n" + "="*90)
print("EXPERIMENT 1: effect of max_concurrent (dev, thr=0.55, no ATR filter)")
print("="*90)
for mc in [1, 2, 3, 5, 0]:   # 0 = unlimited
    r = backtest_variant(sig_dev, threshold=0.55, max_conc=mc, min_atr_bps=0)
    print(f"max_conc={mc:>2}: n={r['n']:>4}  win={r['win']:.3f}  "
          f"gross={r['gross']:+.6f}  net={r['net']:+.6f}  PF={r['pf']:.3f}")

print("\n" + "="*90)
print("EXPERIMENT 2: effect of ATR filter (dev, thr=0.55, max_conc=1)")
print("="*90)
for atr in [0, 2, 3, 4, 5]:
    r = backtest_variant(sig_dev, threshold=0.55, max_conc=1, min_atr_bps=atr)
    print(f"min_atr={atr:>2}bps: n={r['n']:>4}  win={r['win']:.3f}  "
          f"gross={r['gross']:+.6f}  net={r['net']:+.6f}  PF={r['pf']:.3f}")

print("\n" + "="*90)
print("EXPERIMENT 3: threshold sweep (dev, max_conc=0, min_atr=3)")
print("="*90)
for thr in [0.50, 0.55, 0.58, 0.60, 0.62]:
    r = backtest_variant(sig_dev, threshold=thr, max_conc=0, min_atr_bps=3)
    print(f"thr={thr:.2f}: n={r['n']:>4}  win={r['win']:.3f}  "
          f"gross={r['gross']:+.6f}  net={r['net']:+.6f}  PF={r['pf']:.3f}")

print("\n" + "="*90)
print("EXPERIMENT 4: same on HOLDOUT (max_conc=0, min_atr=3)")
print("="*90)
for thr in [0.50, 0.55, 0.58, 0.60, 0.62]:
    r = backtest_variant(sig_hold, threshold=thr, max_conc=0, min_atr_bps=3)
    print(f"thr={thr:.2f}: n={r['n']:>4}  win={r['win']:.3f}  "
          f"gross={r['gross']:+.6f}  net={r['net']:+.6f}  PF={r['pf']:.3f}")