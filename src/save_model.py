"""ذخیره مدل نهایی روی DEV data."""
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import pickle

from features_v2_mtf_only import (
    build_extended_features_mtf_only, select_features_v2_mtf_only
)
from labeling import triple_barrier_next_bar, attach_labels
from meta_model import build_meta_target

DEV_FILE = Path("data/raw_hist/eurusd_5m_dev.parquet")   # ← dev
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)
LOOKBACK = 15
THRESHOLD = 0.60


def primary_breakout_lb15(df):
    hi = df["high"].rolling(LOOKBACK).max().shift(1)
    lo = df["low"].rolling(LOOKBACK).min().shift(1)
    out = pd.Series(0, index=df.index)
    out[df["close"] > hi] = 1
    out[df["close"] < lo] = -1
    return out


def main():
    df_5m = pd.read_parquet(DEV_FILE)
    print(f"dev rows: {len(df_5m):,}")

    df = build_extended_features_mtf_only(df_5m)
    labels = triple_barrier_next_bar(df, horizon=18, tp_mult=2.0, sl_mult=2.0)
    df = attach_labels(df, labels)

    df["primary_direction"] = primary_breakout_lb15(df)
    df = build_meta_target(df)

    feats = select_features_v2_mtf_only(df)
    exclude = {"primary_direction", "meta_target", "meta_p", "fold"}
    feats = [c for c in feats if c not in exclude]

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

    with open(MODELS / "lgb_lb15.pkl", "wb") as f:
        pickle.dump({
            "model": model,
            "features": feats,
            "lookback": LOOKBACK,
            "threshold": THRESHOLD,
            "tp_mult": 2.0,
            "sl_mult": 2.0,
            "horizon": 18,
            "trained_at": pd.Timestamp.now("UTC").isoformat(),
            "training_rows": len(train),
        }, f)

    from sklearn.metrics import roc_auc_score
    print(f"saved -> models/lgb_lb15.pkl")
    print(f"train AUC (only reference, not OOF!): "
          f"{roc_auc_score(train['meta_target'], model.predict(train[feats])):.4f}")


if __name__ == "__main__":
    main()