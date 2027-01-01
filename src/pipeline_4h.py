"""Pipeline 4h — بهترین شانس اقتصادی."""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path
import time

from mtf_features import add_mtf_4h_features
from labeling import triple_barrier_next_bar, attach_labels
from primary_signals import primary_breakout
from meta_model import build_meta_target, train_meta_walk_forward, labeled_auc
from backtest import backtest_meta
from bootstrap import block_bootstrap_auc, block_bootstrap_trades

DEV_5M = Path("data/raw_hist/eurusd_5m_dev.parquet")
HOLD_5M = Path("data/raw_hist/eurusd_5m_holdout.parquet")
PROCESSED = Path("data/processed")


def resample_4h(df_5m):
    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    out = df_5m.resample("4h", label="left", closed="left").agg(agg)
    out = out.dropna(how="all")
    out = out[out["high"] > out["low"]]
    return out.sort_index()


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
        auc = labeled_auc(oof)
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
