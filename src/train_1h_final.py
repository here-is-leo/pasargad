"""1h final train: threshold sweep + save model. Bootstrap skipped."""
import pandas as pd
import numpy as np
import pickle
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from pathlib import Path

from features import build_features as build_base_features
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target, train_meta_walk_forward
from backtest import backtest_meta

DATA_1H = Path("data/raw_hist_old/eurusd_1h_old.parquet")
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)

LB = 20
HORIZON = 24
THRESHOLD = 0.60


def add_mtf_1h_features(df_1h):
    df = build_base_features(df_1h)

    def resample_htf(tf_min):
        agg = {"open": "first", "high": "max",
               "low": "min", "close": "last"}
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
    print("Loading 1h...")
    df_1h = pd.read_parquet(DATA_1H)
    df = add_mtf_1h_features(df_1h)
    print(f"features built: {len(df):,} rows")

    labels = triple_barrier_next_bar(df, horizon=HORIZON,
                                     tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)
    df["primary_direction"] = primary_breakout(df, lookback=LB)
    df = build_meta_target(df)

    feats = select_features(df)
    print(f"features: {len(feats)}")

    print("\nWalk-forward...")
    oof = train_meta_walk_forward(df, feats, n_folds=5, embargo=30)

    oof_lab = oof[oof["meta_target"].notna()]
    auc = roc_auc_score(oof_lab["meta_target"], oof_lab["meta_p"])
    print(f"\nOOF AUC: {auc:.4f} (n_labeled={len(oof_lab):,})")

    print(f"\n{'thr':>5} {'n':>6} {'tout':>5} {'win':>6} "
          f"{'gross':>10} {'net':>10} {'PF':>7}")
    best = None
    for thr in [0.50, 0.55, 0.58, 0.60, 0.63, 0.65, 0.70]:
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
        print(f"\nbest thr={best[0]:.2f}  net={best[1]['net_avg']:+.6f}  "
              f"PF={best[1]['profit_factor']:.3f}")

    # Save final model on ALL labeled data
    train = df[df["meta_target"].notna()].copy()
    print(f"\nTraining final model on {len(train):,} rows...")
    params = {
        "objective": "binary", "metric": "auc",
        "learning_rate": 0.02, "num_leaves": 7, "max_depth": 3,
        "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.7, "reg_lambda": 5.0, "reg_alpha": 1.0,
        "n_jobs": -1, "verbose": -1, "seed": 42,
    }
    dtrain = lgb.Dataset(train[feats], label=train["meta_target"])
    model = lgb.train(params, dtrain, num_boost_round=300)

    with open(MODELS / "lgb_1h.pkl", "wb") as f:
        pickle.dump({
            "model": model, "features": feats,
            "lookback": LB, "threshold": THRESHOLD,
            "tp_mult": 2.0, "sl_mult": 2.0, "horizon": HORIZON,
            "trained_at": pd.Timestamp.now("UTC").isoformat(),
            "training_rows": len(train),
        }, f)
    print(f"saved -> models/lgb_1h.pkl")


if __name__ == "__main__":
    main()