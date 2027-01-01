"""1h pipeline روی 2000-2023 — آخرین تست.

تایم‌استامپ‌های HistData هنگام خواندن یک‌بار به UTC تبدیل می‌شوند
(src/histdata_time.py)؛ شیفت دستی +5h حذف شده است.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path
import time

from mtf_features import add_mtf_1h_features
from histdata_time import parse_histdata_timestamps
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target, train_meta_walk_forward, labeled_auc
from backtest import backtest_meta
from bootstrap import block_bootstrap_auc, block_bootstrap_trades

# 1h از 5m 2018-2023 + 5m 2024-2026 می‌سازیم
# ولی ساده‌تر: از 4h_old بسازیم (resample به 1h نمی‌شود از 4h)
# پس باید 1m را دوباره بخوانیم و 1h بسازیم

DATA_DIR = Path("data/raw_hist_old")
PROCESSED = Path("data/processed")


def load_1m_to_1h():
    """از 1m CSVها، 1h بساز."""
    csvs = sorted(DATA_DIR.glob("DAT_ASCII_EURUSD_M1_*.csv"))
    dfs = []
    for p in csvs:
        d = pd.read_csv(
            p, sep=";", header=None,
            names=["timestamp", "open", "high", "low", "close", "volume"],
        )
        d = d.set_index(parse_histdata_timestamps(d["timestamp"]))
        dfs.append(d)
    full = pd.concat(dfs).sort_index()
    full = full[~full.index.duplicated(keep="first")]

    agg = {"open": "first", "high": "max",
           "low": "min", "close": "last", "volume": "sum"}
    df_1h = full.resample("1h", label="left", closed="left").agg(agg).dropna()
    df_1h = df_1h[df_1h["high"] > df_1h["low"]].sort_index()

    path = DATA_DIR / "eurusd_1h_old.parquet"
    df_1h.to_parquet(path)
    print(f"saved {len(df_1h):,} rows -> {path}")
    return df_1h


def primary_breakout(df, lookback=20):
    hi = df["high"].rolling(lookback).max().shift(1)
    lo = df["low"].rolling(lookback).min().shift(1)
    out = pd.Series(0, index=df.index)
    out[df["close"] > hi] = 1
    out[df["close"] < lo] = -1
    return out


def select_features(df):
    meta = {"open", "high", "low", "close", "volume",
            "label", "exit_idx", "ret_at_exit",
            "entry_price", "exit_price", "entry_time", "exit_time",
            "elapsed_minutes", "ambiguous", "gap_through_stop",
            "gap_through_tp", "primary_direction", "meta_target",
            "meta_p", "fold"}
    return [c for c in df.columns
            if c not in meta and np.issubdtype(df[c].dtype, np.number)]


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    print("Loading 1h from 1m CSVs...")
    df_1h = load_1m_to_1h()
    print(f"raw 1h: {len(df_1h):,} rows")
    print(f"range: {df_1h.index.min()} -> {df_1h.index.max()}")

    print("\nBuilding MTF features...")
    df = add_mtf_1h_features(df_1h)
    print(f"after features: {len(df):,} rows, {df.shape[1]} cols")

    print("\nLabeling (tp=2.0, sl=2.0, h=24 = 1 day)...")
    labels = triple_barrier_next_bar(df, horizon=24, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)
    print(f"label dist:\n{df['label'].value_counts(normalize=True).sort_index()}")

    for lb in [20, 40]:
        print(f"\n{'='*72}\nLB={lb}\n{'='*72}")
        d = df.copy()
        d["primary_direction"] = primary_breakout(d, lookback=lb)
        d = build_meta_target(d)
        n_meta = d["meta_target"].notna().sum()
        print(f"labeled: {n_meta:,}, success: {d['meta_target'].mean():.3f}")

        feats = select_features(d)
        print(f"features: {len(feats)}")

        t0 = time.time()
        oof = train_meta_walk_forward(d, feats, n_folds=5, embargo=30)
        print(f"training: {time.time()-t0:.1f}s")

        oof_lab = oof[oof["meta_target"].notna()]
        auc = labeled_auc(oof)
        print(f"\nOOF AUC: {auc:.4f}  (n_labeled={len(oof_lab):,})")

        bs = block_bootstrap_auc(oof)
        if "error" not in bs:
            print(f"bootstrap AUC: {bs['auc_mean']:.4f} "
                  f"CI=[{bs['ci_low_5']:.4f}, {bs['ci_high_95']:.4f}] "
                  f"p(AUC>0.5)={bs['p_auc_gt_0.5']:.2%}")

        print(f"\n{'thr':>5} {'n':>6} {'tout':>5} {'win':>6} "
              f"{'gross':>10} {'net':>10} {'PF':>7}")
        for thr in [0.50, 0.55, 0.60, 0.65]:
            r = backtest_meta(oof, threshold=thr)
            n = r.get("n_trades", 0)
            if n > 0:
                print(f"{thr:>5.2f} {n:>6d} {r.get('n_timeout',0):>5d} "
                      f"{r['win_rate']:>6.3f} "
                      f"{r['gross_avg']:>+10.6f} {r['net_avg']:>+10.6f} "
                      f"{r['profit_factor']:>7.3f}")

        oof.to_parquet(PROCESSED / f"oof_1h_old_lb{lb}.parquet")


if __name__ == "__main__":
    main()
