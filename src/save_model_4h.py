"""ذخیره مدل 4h — LB=10، 2000-2017."""
import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
from pathlib import Path

from features import build_features as build_base_features
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target

DATA_4H = Path("data/raw_hist_old/eurusd_4h_old.parquet")
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)
LB = 10
THRESHOLD = 0.60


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


def main():
    df_4h = pd.read_parquet(DATA_4H)
    df = add_mtf_4h_features(df_4h)
    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)
    df["primary_direction"] = primary_breakout(df, lookback=LB)
    df = build_meta_target(df)

    feats = [c for c in df.columns
             if c not in {"open","high","low","close","volume",
                          "label","exit_idx","ret_at_exit",
                          "entry_price","exit_price","entry_time","exit_time",
                          "elapsed_minutes","ambiguous","gap_through_stop",
                          "gap_through_tp","primary_direction","meta_target",
                          "meta_p","fold"}
             and np.issubdtype(df[c].dtype, np.number)]

    train = df[df["meta_target"].notna()].copy()
    print(f"training on {len(train):,} labeled rows, {len(feats)} features")

    params = {
        "objective": "binary", "metric": "auc",
        "learning_rate": 0.02, "num_leaves": 7, "max_depth": 3,
        "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.7, "reg_lambda": 5.0, "reg_alpha": 1.0,
        "n_jobs": -1, "verbose": -1, "seed": 42,
    }
    dtrain = lgb.Dataset(train[feats], label=train["meta_target"])
    model = lgb.train(params, dtrain, num_boost_round=300)

    with open(MODELS / "lgb_4h.pkl", "wb") as f:
        pickle.dump({
            "model": model, "features": feats,
            "lookback": LB, "threshold": THRESHOLD,
            "tp_mult": 2.0, "sl_mult": 2.0, "horizon": 12,
            "trained_at": pd.Timestamp.now("UTC").isoformat(),
            "training_rows": len(train),
        }, f)

    from sklearn.metrics import roc_auc_score
    print(f"saved -> models/lgb_4h.pkl")
    print(f"train AUC (reference only): "
          f"{roc_auc_score(train['meta_target'], model.predict(train[feats])):.4f}")


if __name__ == "__main__":
    main()