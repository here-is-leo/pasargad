"""مقایسه‌ی درست max_concurrent=0,1,2,3,0 روی OOF dev و holdout."""
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import roc_auc_score

from features_v2_mtf_only import (
    build_extended_features_mtf_only, select_features_v2_mtf_only
)
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target, train_meta_walk_forward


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
    return build_meta_target(df)


def backtest_v2(sig, threshold, max_conc, cost_bps=1.5):
    """max_conc=0 → unlimited, >0 → لیست خروج‌ها."""
    d = sig[sig["meta_p"] >= threshold].copy()
    d = d[d["entry_time"].notna() & d["exit_time"].notna()]
    d = d[~d["ambiguous"].fillna(False).astype(bool)]
    d = d.sort_values("entry_time")

    cost = cost_bps / 10000.0
    trades = []
    occupied = []   # list of exit times

    for _, row in d.iterrows():
        if max_conc > 0:
            # active trades: exit_time > entry_time
            active = sum(1 for t in occupied if t > row["entry_time"])
            if active >= max_conc:
                continue
        direction = int(row["primary_direction"])
        entry, exit_ = row["entry_price"], row["exit_price"]
        gross = (exit_ - entry) / entry if direction == 1 else (entry - exit_) / entry
        trades.append({"gross": gross, "net": gross - cost,
                       "exit_time": row["exit_time"],
                       "atr_norm": row["atr_14_norm"]})
        occupied.append(row["exit_time"])

    if not trades:
        return {"n": 0, "win": np.nan, "gross": np.nan, "net": np.nan, "pf": np.nan}

    t = pd.DataFrame(trades)
    w = t["net"] > 0
    gl = abs(t.loc[~w, "net"].sum())
    pf = t.loc[w, "net"].sum() / gl if gl > 0 else 999.0
    return {"n": len(t), "win": float(w.mean()),
            "gross": float(t["gross"].mean()),
            "net": float(t["net"].mean()), "pf": float(pf)}


def main():
    print("Loading dev OOF (walk-forward)...")
    df_dev = prepare("data/raw_hist/eurusd_5m_dev.parquet")
    feats = select_features_v2_mtf_only(df_dev)
    feats = [c for c in feats if c not in
             {"primary_direction", "meta_target", "meta_p", "fold"}]
    oof_dev = train_meta_walk_forward(df_dev, feats, n_folds=5, embargo=60)

    print("Loading holdout (final model)...")
    with open("models/lgb_lb15.pkl", "rb") as f:
        bundle = pickle.load(f)
    df_hold = prepare("data/raw_hist/eurusd_5m_holdout.parquet")
    sig_hold = df_hold[df_hold["primary_direction"].isin([-1, 1])].copy()
    sig_hold["meta_p"] = bundle["model"].predict(sig_hold[bundle["features"]])

    def show(name, sig):
        print(f"\n=== {name} ===")
        print(f"{'thr':>5} {'mc':>3} {'n':>5} {'win':>7} {'gross':>11} {'net':>11} {'PF':>8}")
        for thr in [0.50, 0.55]:
            for mc in [1, 2, 3, 0]:
                r = backtest_v2(sig, threshold=thr, max_conc=mc)
                print(f"{thr:>5.2f} {mc:>3} {r['n']:>5} {r['win']:>7.3f} "
                      f"{r['gross']:>+11.6f} {r['net']:>+11.6f} {r['pf']:>8.3f}")

    show("DEV OOF", oof_dev)
    show("HOLDOUT", sig_hold)

    # check labeled success rates for reference
    print("\n=== Reference: labeled success rate (p>=thr) ===")
    for name, sig in [("dev_oof", oof_dev), ("holdout", sig_hold)]:
        for thr in [0.50, 0.55]:
            sub = sig[(sig["meta_p"] >= thr) & (sig["meta_target"].notna())]
            if len(sub) > 0:
                print(f"{name:8s} thr={thr:.2f}: n_labeled={len(sub):>4} "
                      f"success={sub['meta_target'].mean():.3f}")


if __name__ == "__main__":
    main()