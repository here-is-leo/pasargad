"""ذخیره مدل 4h — LB=10، 2000-2017."""
import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
from pathlib import Path

from mtf_features import add_mtf_4h_features
from labeling import triple_barrier_next_bar, attach_labels
from primary_signals import primary_breakout
from meta_model import build_meta_target

DATA_4H = Path("data/raw_hist_old/eurusd_4h_old.parquet")
MODELS = Path("models")
LB = 10
THRESHOLD = 0.60


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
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
