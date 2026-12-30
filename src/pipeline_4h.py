"""Pipeline 4h — بهترین شانس اقتصادی."""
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

DEV_5M = Path("data/raw_hist/eurusd_5m_dev.parquet")
HOLD_5M = Path("data/raw_hist/eurusd_5m_holdout.parquet")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(exist_ok=True)


def resample_4h(df_5m):
    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    out = df_5m.resample("4h", label="left", closed="left").agg(agg)
    out = out.dropna(how="all")
    out = out[out["high"] > out["low"]]
    return out.sort_index()


def add_mtf_4h_features(df_4h):
    """base features + 12h/1d/2d MTF."""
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
        feats = feats.shift(1)  # فقط کندل کامل‌شده‌ی قبلی
        feats = feats.reindex(df.index, method="ffill")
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
    print("Loading dev 5m and resampling to 4h...")
    df_5m = pd.read_parquet(DEV_5M)
    df_4h = resample_4h(df_5m)
    print(f"dev 4h: {len(df_4h):,} rows, "
          f"{df_4h.index.min()} -> {df_4h.index.max()}")

    print("Building 4h features...")
    df = add_mtf_4h_features(df_4h)
    print(f"after features: {len(df):,} rows, {df.shape[1]} cols")

    print("Labeling (tp=2.0, sl=2.0, h=12 = 2 days)...")
    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)
    print(f"label dist:\n{df['label'].value_counts(normalize=True).sort_index()}")

    results = []
    for lb in [5, 10, 20]:
        print(f"\n{'='*72}\nLOOKBACK = {lb}\n{'='*72}")
        d = df.copy()
        d["primary_direction"] = primary_breakout(d, lookback=lb)
        d = build_meta_target(d)

        n_meta = d["meta_target"].notna().sum()
        print(f"labeled: {n_meta:,}, success: {d['meta_target'].mean():.3f}")

        feats = select_features(d)
        print(f"features: {len(feats)}")

        if n_meta < 200:
            print("too few samples, skipping")
            continue

        try:
            t0 = time.time()
            oof = train_meta_walk_forward(d, feats, n_folds=5, embargo=20)
            print(f"training: {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        oof_lab = oof[oof["meta_target"].notna()]
        auc = roc_auc_score(oof_lab["meta_target"], oof_lab["meta_p"])
        print(f"meta OOF AUC: {auc:.4f}")

        bs = block_bootstrap_auc(oof)
        if "error" not in bs:
            print(f"bootstrap AUC: {bs['auc_mean']:.4f} "
                  f"CI=[{bs['ci_low_5']:.4f}, {bs['ci_high_95']:.4f}] "
                  f"p(AUC>0.5)={bs['p_auc_gt_0.5']:.2%}")

        print(f"\nthreshold sweep (4h, cost=1.5 bps):")
        print(f"{'thr':>5} {'n':>5} {'win':>6} {'gross':>10} {'net':>10} {'PF':>7}")
        best = None
        for thr in [0.50, 0.55, 0.60, 0.65]:
            r = backtest_meta(oof, threshold=thr)
            n = r.get("n_trades", 0)
            if n > 0:
                print(f"{thr:>5.2f} {n:>5d} {r['win_rate']:>6.3f} "
                      f"{r['gross_avg']:>+10.6f} {r['net_avg']:>+10.6f} "
                      f"{r['profit_factor']:>7.3f}")
                if best is None or r["net_avg"] > best[1]["net_avg"]:
                    best = (thr, r)

        if best is not None:
            results.append({
                "lb": lb, "auc": auc, "best_thr": best[0],
                "n": int(best[1]["n_trades"]),
                "win": best[1]["win_rate"],
                "gross": best[1]["gross_avg"],
                "net": best[1]["net_avg"],
                "pf": best[1]["profit_factor"],
            })

        oof.to_parquet(PROCESSED / f"oof_4h_lb{lb}.parquet")

    print("\n" + "="*72)
    print("4H SUMMARY (DEV)")
    print("="*72)
    if results:
        print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()