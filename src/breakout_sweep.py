"""Sweep lookback و TP/SL برای breakout_20."""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import config
from features_v2 import build_extended_features, select_features_v2
from labeling import triple_barrier_next_bar, attach_labels
from calendar_filter import filter_calendar
from meta_model import build_meta_target, train_meta_walk_forward
from backtest import backtest_meta
from bootstrap import block_bootstrap_auc, block_bootstrap_trades


def primary_breakout(df, lookback):
    hi = df["high"].rolling(lookback).max().shift(1)
    lo = df["low"].rolling(lookback).min().shift(1)
    out = pd.Series(0, index=df.index)
    out[df["close"] > hi] = 1
    out[df["close"] < lo] = -1
    return out


def run(df, lookback, tp, sl, horizon):
    print(f"\n{'='*72}\nLB={lookback} TP={tp} SL={sl} H={horizon}\n{'='*72}")

    d = df.copy()
    d["primary_direction"] = primary_breakout(d, lookback=lookback)
    n_sig = (d["primary_direction"] != 0).sum()
    print(f"signals: {n_sig:,} ({n_sig/len(d):.2%})")

    labels = triple_barrier_next_bar(
        d, horizon=horizon, tp_mult=tp, sl_mult=sl,
    )
    d = attach_labels(d, labels)
    d = build_meta_target(d)

    feats = select_features_v2(d)
    exclude = {"primary_direction", "meta_target", "meta_p", "fold"}
    feats = [c for c in feats if c not in exclude]

    oof = train_meta_walk_forward(d, feats, n_folds=5, embargo=60)
    auc = roc_auc_score(oof["meta_target"], oof["meta_p"])
    print(f"meta OOF AUC: {auc:.4f}")

    res = []
    for t in [0.55, 0.60, 0.65, 0.70, 0.75]:
        r = backtest_meta(oof, threshold=t)
        if r.get("n_trades", 0) > 0:
            res.append(r)
    res_df = pd.DataFrame(res)
    if len(res_df) > 0:
        print(res_df[["threshold", "n_trades", "win_rate",
                       "gross_avg", "net_avg", "profit_factor"]].to_string(index=False))
    return auc, res_df


if __name__ == "__main__":
    df_5m = pd.read_parquet(config.EURUSD_FILE)
    df = build_extended_features(df_5m, raw_dir=config.DATA_RAW)
    df = filter_calendar(df, exclude_holidays=True)

    print("\n" + "#" * 72)
    print("# Testing lookback values (TP/SL fixed at 2/2, H=18)")
    print("#" * 72)
    results = []
    for lb in [10, 15, 20, 30, 40]:
        try:
            auc, res_df = run(df, lookback=lb, tp=2.0, sl=2.0, horizon=18)
            if len(res_df) > 0:
                best = res_df.loc[res_df["net_avg"].idxmax()]
                results.append({
                    "lookback": lb, "auc": auc,
                    "best_thr": best["threshold"],
                    "n": int(best["n_trades"]),
                    "win": best["win_rate"],
                    "gross": best["gross_avg"],
                    "net": best["net_avg"],
                    "pf": best["profit_factor"],
                })
        except Exception as e:
            print(f"ERROR lookback={lb}: {e}")

    print("\n" + "=" * 72)
    print("LOOKBACK SUMMARY")
    print("=" * 72)
    if results:
        print(pd.DataFrame(results).to_string(index=False))