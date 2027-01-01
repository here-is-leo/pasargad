"""آیا meta-model بهتر از خود primary است؟"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from pathlib import Path

from mtf_features import add_mtf_4h_features
from labeling import triple_barrier_next_bar, attach_labels
from primary_signals import primary_breakout
from meta_model import build_meta_target, train_meta_walk_forward
from backtest import backtest_meta, extract_trades, profit_factor

DATA_4H = Path("data/raw_hist_old/eurusd_4h_old.parquet")


def backtest_raw_primary(sig, cost_bps=1.5):
    """همه‌ی سیگنال‌های breakout — بدون فیلتر meta.

    از استخراج‌کننده‌ی مشترک استفاده می‌کند؛ برای پذیرش همه‌ی سیگنال‌ها
    meta_p موقتاً 1.0 گذاشته می‌شود (baseline = هر سیگنال، بدون فیلتر).
    """
    d = sig.copy()
    d["meta_p"] = 1.0
    t = extract_trades(d, threshold=0.0, cost_bps=cost_bps)
    if len(t) == 0:
        return {"n": 0}
    return {
        "n": len(t),
        "win": float((t["net_ret"] > 0).mean()),
        "gross": float(t["gross_ret"].mean()),
        "net": float(t["net_ret"].mean()),
        "pf": profit_factor(t["net_ret"]),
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
