"""Pipeline کامل روی dev data — بدون holdout."""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path
import time

from features_v2_mtf_only import (
    build_extended_features_mtf_only, select_features_v2_mtf_only
)
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target, train_meta_walk_forward
from backtest import backtest_meta
from bootstrap import block_bootstrap_auc, block_bootstrap_trades

DEV_FILE = Path("data/raw_hist/eurusd_5m_dev.parquet")   # ← فقط dev!
PROCESSED = Path("data/processed")
PROCESSED.mkdir(exist_ok=True)


def primary_breakout(df, lookback=15):
    hi = df["high"].rolling(lookback).max().shift(1)
    lo = df["low"].rolling(lookback).min().shift(1)
    out = pd.Series(0, index=df.index)
    out[df["close"] > hi] = 1
    out[df["close"] < lo] = -1
    return out


def main():
    print("Loading DEV EURUSD 5m...")
    df_5m = pd.read_parquet(DEV_FILE)
    print(f"raw dev 5m: {len(df_5m):,} rows, "
          f"{df_5m.index.min()} -> {df_5m.index.max()}")

    print("\nBuilding MTF-only features...")
    df = build_extended_features_mtf_only(df_5m)

    print("\nLabeling (tp=2.0, sl=2.0, h=18)...")
    labels = triple_barrier_next_bar(df, horizon=18, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)
    print(f"label dist:\n{df['label'].value_counts(normalize=True).sort_index()}")

    results = []
    for lb in [15, 20]:   # تست LB=15 و 20
        print(f"\n{'='*72}\nLOOKBACK = {lb}\n{'='*72}")
        d = df.copy()
        d["primary_direction"] = primary_breakout(d, lookback=lb)
        d = build_meta_target(d)

        n_meta = d["meta_target"].notna().sum()
        print(f"labeled sample: {n_meta:,}, "
              f"success_rate: {d['meta_target'].mean():.3f}")

        feats = select_features_v2_mtf_only(d)
        exclude = {"primary_direction", "meta_target", "meta_p", "fold"}
        feats = [c for c in feats if c not in exclude]
        print(f"features: {len(feats)}")

        t0 = time.time()
        oof = train_meta_walk_forward(d, feats, n_folds=5, embargo=60)
        print(f"training: {time.time()-t0:.1f}s")

        # ── AUC فقط روی ردیف‌های برچسب‌دار (TP/SL) ──
        oof_lab = oof[oof["meta_target"].notna()]
        auc = roc_auc_score(oof_lab["meta_target"], oof_lab["meta_p"])
        print(f"meta OOF AUC (labeled {len(oof_lab):,}): {auc:.4f}")

        bs = block_bootstrap_auc(oof)
        if "error" not in bs:
            print(f"bootstrap AUC: {bs['auc_mean']:.4f} "
                  f"CI=[{bs['ci_low_5']:.4f}, {bs['ci_high_95']:.4f}] "
                  f"p(AUC>0.5)={bs['p_auc_gt_0.5']:.2%}")

        print(f"\nthreshold sweep (شامل timeout):")
        print(f"{'thr':>5} {'n':>6} {'tout':>5} {'win':>6} "
              f"{'gross':>10} {'net':>10} {'PF':>7}")
        best = None
        for thr in [0.50, 0.55, 0.60, 0.65, 0.70]:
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
                print(f"bootstrap trades (thr={best[0]:.2f}, "
                      f"n={bt['n_trades']}, n_dates={bt['n_dates']}): "
                      f"PF={bt['pf_mean']:.3f} CI=[{pf_ci[0]:.3f}, {pf_ci[1]:.3f}] "
                      f"p(PF>1)={bt['p_pf_gt_1']:.2%}")
            results.append({
                "lb": lb, "auc": auc,
                "best_thr": best[0],
                "n": int(best[1]["n_trades"]),
                "timeout": int(best[1].get("n_timeout", 0)),
                "win": best[1]["win_rate"],
                "gross": best[1]["gross_avg"],
                "net": best[1]["net_avg"],
                "pf": best[1]["profit_factor"],
            })

        oof.to_parquet(PROCESSED / f"oof_dev_lb{lb}.parquet")

    print("\n" + "="*72)
    print("DEV SUMMARY")
    print("="*72)
    if results:
        print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()