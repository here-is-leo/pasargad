"""1h pipeline روی 2000-2023 — آخرین تست."""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path
import time

from features import build_features as build_base_features
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target, train_meta_walk_forward
from backtest import backtest_meta
from bootstrap import block_bootstrap_auc, block_bootstrap_trades

# 1h از 5m 2018-2023 + 5m 2024-2026 می‌سازیم
# ولی ساده‌تر: از 4h_old بسازیم (resample به 1h نمی‌شود از 4h)
# پس باید 1m را دوباره بخوانیم و 1h بسازیم

DATA_DIR = Path("data/raw_hist_old")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(exist_ok=True)


def load_1m_to_1h():
    """از 1m CSVها، 1h بساز."""
    csvs = sorted(DATA_DIR.glob("DAT_ASCII_EURUSD_M1_*.csv"))
    dfs = []
    for p in csvs:
        d = pd.read_csv(
            p, sep=";", header=None,
            names=["timestamp", "open", "high", "low", "close", "volume"],
        )
        d["timestamp"] = pd.to_datetime(
            d["timestamp"], format="%Y%m%d %H%M%S", utc=True
        )
        dfs.append(d.set_index("timestamp"))
    full = pd.concat(dfs).sort_index()
    full = full[~full.index.duplicated(keep="first")]
    full.index = full.index + pd.Timedelta(hours=5)  # EST→UTC

    agg = {"open": "first", "high": "max",
           "low": "min", "close": "last", "volume": "sum"}
    df_1h = full.resample("1h", label="left", closed="left").agg(agg).dropna()
    df_1h = df_1h[df_1h["high"] > df_1h["low"]].sort_index()

    path = DATA_DIR / "eurusd_1h_old.parquet"
    df_1h.to_parquet(path)
    print(f"saved {len(df_1h):,} rows -> {path}")
    return df_1h


def add_mtf_1h_features(df_1h):
    df = build_base_features(df_1h)
    def resample_htf(tf_min):
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        return df_1h.resample(f"{tf_min}min", label="left",
                              closed="left").agg(agg).dropna()
    for tf_min, prefix in [(240, "tf4h"), (1440, "tf1d"), (4320, "tf3d")]:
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
        auc = roc_auc_score(oof_lab["meta_target"], oof_lab["meta_p"])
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