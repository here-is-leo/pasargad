"""4h pipeline روی داده‌های 2000-2017."""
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

DATA_4H = Path("data/raw_hist_old/eurusd_4h_old.parquet")
PROCESSED = Path("data/processed")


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
    print(f"Loading {DATA_4H}...")
    df_4h = pd.read_parquet(DATA_4H)
    print(f"raw 4h: {len(df_4h):,} rows")
    print(f"range:  {df_4h.index.min()} -> {df_4h.index.max()}")

    print("\nBuilding MTF features...")
    df = add_mtf_4h_features(df_4h)
    print(f"after features: {len(df):,} rows, {df.shape[1]} cols")

    print("\nLabeling (tp=2.0, sl=2.0, h=12 = 2 days)...")
    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)
    vc = df["label"].value_counts(normalize=True).sort_index()
    print(f"label dist:\n{vc}")

    for lb in [10, 20]:
        print(f"\n{'='*72}")
        print(f"LOOKBACK = {lb}")
        print(f"{'='*72}")

        d = df.copy()
        d["primary_direction"] = primary_breakout(d, lookback=lb)
        d = build_meta_target(d)

        n_meta = d["meta_target"].notna().sum()
        if n_meta < 200:
            print(f"too few labeled ({n_meta}), skipping")
            continue
        print(f"labeled: {n_meta:,}, success: {d['meta_target'].mean():.3f}")

        feats = select_features(d)
        print(f"features: {len(feats)}")

        t0 = time.time()
        oof = train_meta_walk_forward(d, feats, n_folds=5, embargo=20)
        print(f"training: {time.time()-t0:.1f}s")

        oof_lab = oof[oof["meta_target"].notna()]
        auc = labeled_auc(oof)
        print(f"\nmeta OOF AUC: {auc:.4f}  (n_labeled={len(oof_lab):,})")

        bs = block_bootstrap_auc(oof)
        if "error" not in bs:
            print(f"bootstrap AUC: {bs['auc_mean']:.4f} "
                  f"CI=[{bs['ci_low_5']:.4f}, {bs['ci_high_95']:.4f}] "
                  f"p(AUC>0.5)={bs['p_auc_gt_0.5']:.2%}")

        print(f"\nthreshold sweep (4h, cost=1.5 bps):")
        print(f"{'thr':>5} {'n':>6} {'tout':>5} {'win':>6} "
              f"{'gross':>10} {'net':>10} {'PF':>7}")
        best = None
        for thr in [0.50, 0.55, 0.60, 0.65]:
            r = backtest_meta(oof, threshold=thr)
            n = r.get("n_trades", 0)
            if n > 0:
                print(f"{thr:>5.2f} {n:>6d} {r.get('n_timeout',0):>5d} "
                      f"{r['win_rate']:>6.3f} "
                      f"{r['gross_avg']:>+10.6f} {r['net_avg']:>+10.6f} "
                      f"{r['profit_factor']:>7.3f}")
                if best is None or r["net_avg"] > best[1]["net_avg"]:
                    best = (thr, r)

        if best is not None:
            bt = block_bootstrap_trades(oof, threshold=best[0])
            if "error" not in bt:
                pf_ci = bt.get("pf_ci", (np.nan, np.nan))
                print(f"\nbootstrap trades (thr={best[0]:.2f}, "
                      f"n={bt.get('n_trades')}, n_dates={bt.get('n_dates')}): "
                      f"PF={bt.get('pf_mean', np.nan):.3f} "
                      f"CI=[{pf_ci[0]:.3f}, {pf_ci[1]:.3f}] "
                      f"p(PF>1)={bt.get('p_pf_gt_1', np.nan):.2%}")

        oof.to_parquet(PROCESSED / f"oof_4h_old_lb{lb}.parquet")


if __name__ == "__main__":
    main()
