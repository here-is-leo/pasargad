"""تست نهایی: مدل 2000-2017 → داده‌ی 2024-2026."""
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import roc_auc_score

from features import build_features as build_base_features
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target

HOLDOUT_5M = "data/raw_hist/eurusd_5m_hist.parquet"
MODEL_4H = "models/lgb_4h.pkl"


def resample_4h(df_5m):
    agg = {"open": "first", "high": "max",
           "low": "min", "close": "last", "volume": "sum"}
    out = df_5m.resample("4h", label="left", closed="left").agg(agg).dropna()
    out = out[out["high"] > out["low"]].sort_index()
    return out


def add_mtf_4h_features(df_4h):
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
        feats = feats.shift(1).reindex(df.index, method="ffill")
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


def backtest(sig, threshold, cost_bps=1.5):
    d = sig[sig["meta_p"] >= threshold].copy()
    d = d[d["entry_time"].notna() & d["exit_time"].notna()]
    d = d[~d["ambiguous"].fillna(False).astype(bool)]
    d = d.sort_values("entry_time")

    cost = cost_bps / 10000.0
    trades = []
    occupied = pd.Timestamp("1970-01-01", tz="UTC")
    for _, row in d.iterrows():
        if row["entry_time"] <= occupied:
            continue
        direction = int(row["primary_direction"])
        entry, exit_ = row["entry_price"], row["exit_price"]
        gross = (exit_ - entry) / entry if direction == 1 else (entry - exit_) / entry
        trades.append({"gross": gross, "net": gross - cost})
        occupied = max(occupied, row["exit_time"])

    if not trades:
        return {"n": 0, "win": np.nan, "gross": np.nan,
                "net": np.nan, "pf": np.nan}
    t = pd.DataFrame(trades)
    w = t["net"] > 0
    gl = abs(t.loc[~w, "net"].sum())
    pf = t.loc[w, "net"].sum() / gl if gl > 0 else 999.0
    return {"n": len(t), "win": float(w.mean()),
            "gross": float(t["gross"].mean()),
            "net": float(t["net"].mean()), "pf": float(pf)}


def main():
    with open(MODEL_4H, "rb") as f:
        bundle = pickle.load(f)
    print(f"loaded 4h model: trained_at={bundle['trained_at']}")
    print(f"  lookback={bundle['lookback']} threshold={bundle['threshold']}")
    print(f"  features={len(bundle['features'])}")

    print("\nLoading 2024-2026 5m...")
    df_5m = pd.read_parquet(HOLDOUT_5M)
    print(f"5m rows: {len(df_5m):,}, range: "
          f"{df_5m.index.min()} -> {df_5m.index.max()}")

    print("\nResampling to 4h...")
    df_4h = resample_4h(df_5m)
    print(f"4h rows: {len(df_4h):,}, range: "
          f"{df_4h.index.min()} -> {df_4h.index.max()}")

    print("\nBuilding MTF features...")
    df = add_mtf_4h_features(df_4h)
    print(f"after features: {len(df):,} rows, {df.shape[1]} cols")

    print("\nLabeling (tp=2.0, sl=2.0, h=12)...")
    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)

    df["primary_direction"] = primary_breakout(df, lookback=bundle["lookback"])
    df = build_meta_target(df)

    sig = df[df["primary_direction"].isin([-1, 1])].copy()
    print(f"\nsignals: {len(sig):,}")

    # پیش‌بینی با مدل 2000-2017
    feats = bundle["features"]
    sig["meta_p"] = bundle["model"].predict(sig[feats])

    labeled = sig[sig["meta_target"].notna()]
    if len(labeled) > 10:
        auc = roc_auc_score(labeled["meta_target"], labeled["meta_p"])
        print(f"\n*** HOLDOUT (2024-2026) AUC: {auc:.4f} "
              f"(n_labeled={len(labeled):,}) ***")

    print(f"\n{'thr':>5} {'n':>6} {'win':>6} {'gross':>10} "
          f"{'net':>10} {'PF':>7}")
    # baseline: همه بدون فیلتر
    r0 = backtest(sig, threshold=0.0)  # همه
    print(f"{'raw':>5} {r0['n']:>6d} {r0['win']:>6.3f} "
          f"{r0['gross']:>+10.6f} {r0['net']:>+10.6f} {r0['pf']:>7.3f}")
    for thr in [0.50, 0.55, 0.60, 0.65, 0.70]:
        r = backtest(sig, threshold=thr)
        if r["n"] > 0:
            print(f"{thr:>5.2f} {r['n']:>6d} {r['win']:>6.3f} "
                  f"{r['gross']:>+10.6f} {r['net']:>+10.6f} {r['pf']:>7.3f}")
        else:
            print(f"{thr:>5.2f} {r['n']:>6d}      —          —          —      —")


if __name__ == "__main__":
    main()
    