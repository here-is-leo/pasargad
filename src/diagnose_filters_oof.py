"""تشخیص درست: OOF برای dev (نه in-sample)، مدل نهایی برای holdout."""
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import roc_auc_score

from features_v2_mtf_only import (
    build_extended_features_mtf_only, select_features_v2_mtf_only
)
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target, train_meta_walk_forward

BUNDLE_PATH = "models/lgb_lb15.pkl"


def prepare(path, lb=15):
    df_raw = pd.read_parquet(path)
    df = build_extended_features_mtf_only(df_raw)
    df = attach_labels(df, triple_barrier_next_bar(
        df, horizon=18, tp_mult=2.0, sl_mult=2.0))
    hi = df["high"].rolling(lb).max().shift(1)
    lo = df["low"].rolling(lb).min().shift(1)
    df["primary_direction"] = 0
    df.loc[df["close"] > hi, "primary_direction"] = 1
    df.loc[df["close"] < lo, "primary_direction"] = -1
    df = build_meta_target(df)
    return df


def backtest(sig, threshold, min_atr_bps, cost_bps=1.5, max_conc=1):
    """max_conc=0 → unlimited, max_conc=1 → sequential."""
    d = sig[sig["meta_p"] >= threshold].copy()
    d = d[d["entry_time"].notna() & d["exit_time"].notna()]
    d = d[~d["ambiguous"].fillna(False).astype(bool)]
    if min_atr_bps > 0:
        d = d[d["atr_14_norm"] >= min_atr_bps / 10000.0]
    d = d.sort_values("entry_time")

    cost = cost_bps / 10000.0
    trades = []
    occupied = pd.Timestamp("1970-01-01", tz="UTC")

    for _, row in d.iterrows():
        if max_conc > 0 and row["entry_time"] <= occupied:
            continue
        direction = int(row["primary_direction"])
        entry = row["entry_price"]
        exit_ = row["exit_price"]
        gross = (exit_ - entry) / entry if direction == 1 else (entry - exit_) / entry
        trades.append({"gross": gross, "net": gross - cost})
        if row["exit_time"] > occupied:
            occupied = row["exit_time"]

    if not trades:
        return {"n": 0, "win": np.nan, "gross": np.nan, "net": np.nan, "pf": np.nan}

    t = pd.DataFrame(trades)
    w = t["net"] > 0
    gross_loss = abs(t.loc[~w, "net"].sum())
    pf = t.loc[w, "net"].sum() / gross_loss if gross_loss > 0 else float("inf")
    return {
        "n": len(t),
        "win": float(w.mean()),
        "gross": float(t["gross"].mean()),
        "net": float(t["net"].mean()),
        "pf": float(pf) if pf != float("inf") else 999.0,
    }


def main():
    print("Loading dev...")
    df_dev = prepare("data/raw_hist/eurusd_5m_dev.parquet")
    feats = select_features_v2_mtf_only(df_dev)
    exclude = {"primary_direction", "meta_target", "meta_p", "fold"}
    feats = [c for c in feats if c not in exclude]

    print("Computing OOF on dev (walk-forward, TRUE out-of-sample)...")
    oof_dev = train_meta_walk_forward(df_dev, feats, n_folds=5, embargo=60)
    oof_dev.to_parquet("data/processed/oof_dev_lb15.parquet")
    labeled_dev = oof_dev[oof_dev["meta_target"].notna()]
    print(f"OOF dev AUC: {roc_auc_score(labeled_dev['meta_target'], labeled_dev['meta_p']):.4f}")

    print("\nLoading holdout and applying final model...")
    with open(BUNDLE_PATH, "rb") as f:
        bundle = pickle.load(f)
    df_hold = prepare("data/raw_hist/eurusd_5m_holdout.parquet")
    sig_hold = df_hold[df_hold["primary_direction"].isin([-1, 1])].copy()
    sig_hold["meta_p"] = bundle["model"].predict(sig_hold[bundle["features"]])
    labeled_hold = sig_hold[sig_hold["meta_target"].notna()]
    print(f"Holdout AUC: {roc_auc_score(labeled_hold['meta_target'], labeled_hold['meta_p']):.4f}")

    # ATR distribution
    print("\n=== ATR distribution (bps) ===")
    for name, sig in [("dev_oof", oof_dev), ("holdout", sig_hold)]:
        atr = sig["atr_14_norm"] * 10000
        print(f"{name:8s}: p25={atr.quantile(0.25):.2f}  "
              f"median={atr.median():.2f}  p75={atr.quantile(0.75):.2f}  "
              f"p90={atr.quantile(0.90):.2f}  max={atr.max():.2f}")

    def show(name, sig):
        print(f"\n=== {name} ===")
        print(f"{'thr':>5} {'atr':>5} {'n':>5} {'win':>7} {'gross':>11} {'net':>11} {'PF':>7}")
        for thr in [0.50, 0.55, 0.58, 0.60]:
            for atr in [0, 2, 3, 4]:
                r = backtest(sig, threshold=thr, min_atr_bps=atr)
                if r["n"] > 0:
                    print(f"{thr:>5.2f} {atr:>5} {r['n']:>5} {r['win']:>7.3f} "
                          f"{r['gross']:>+11.6f} {r['net']:>+11.6f} {r['pf']:>7.3f}")
                else:
                    print(f"{thr:>5.2f} {atr:>5}     0     nan         nan         nan     nan")

    show("DEV — OOF (true out-of-sample, walk-forward)", oof_dev)
    show("HOLDOUT — final model on unseen data", sig_hold)


if __name__ == "__main__":
    main()