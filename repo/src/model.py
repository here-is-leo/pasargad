"""LightGBM + walk-forward with proper timestamps and timeout handling."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss


def make_lgb(params=None, num_boost_round=300):
    default_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.02,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_lambda": 5.0,
        "reg_alpha": 1.0,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 42,
    }
    if params:
        default_params.update(params)
    return default_params, num_boost_round


def train_walk_forward(df, feature_cols, target_col="label",
                       n_folds=5, embargo=50, min_train_frac=0.4,
                       lgb_params=None):
    """
    df: indexed by timestamp (DatetimeIndex, UTC).
    Train on label in {0, 1} only.
    Predict on all non-NaN rows (including timeout=-1) so OOF is complete.
    """
    df = df.sort_index()
    df_valid = df[df[target_col].notna()].copy()
    n = len(df_valid)
    start_val = int(n * min_train_frac)
    fold_size = (n - start_val) // n_folds
    print(f"usable rows: {n:,}  start_val: {start_val:,}  fold_size: {fold_size:,}")

    oof = []
    params, rounds = make_lgb(params=lgb_params)

    for f in range(n_folds):
        val_start = start_val + f * fold_size
        val_end = min(val_start + fold_size, n)
        train_end = val_start - embargo
        if train_end <= 100 or val_end <= val_start:
            continue

        train = df_valid.iloc[:train_end]
        val = df_valid.iloc[val_start:val_end].copy()

        train_bin = train[train[target_col].isin([0, 1])]
        if len(train_bin) < 100 or len(val) < 20:
            print(f"fold {f}: skipped (train={len(train_bin)}, val={len(val)})")
            continue

        dtrain = lgb.Dataset(train_bin[feature_cols], label=train_bin[target_col])
        model = lgb.train(params, dtrain, num_boost_round=rounds)

        val["p_up"] = model.predict(val[feature_cols])
        val["fold"] = f
        oof.append(val)

        val_bin = val[val[target_col].isin([0, 1])]
        if len(val_bin) > 0:
            auc = roc_auc_score(val_bin[target_col], val_bin["p_up"])
            acc = accuracy_score(val_bin[target_col],
                                 (val_bin["p_up"] > 0.5).astype(int))
            print(f"fold {f}: n_train={len(train_bin):,} n_val={len(val):,} "
                  f"(bin={len(val_bin):,}) auc={auc:.4f} acc={acc:.4f}")

    if not oof:
        raise RuntimeError("no valid fold")
    return pd.concat(oof).sort_index()


def evaluate_oof(oof, target_col="label"):
    """AUC/acc/brier فقط روی ردیف‌های باینری (TP/SL)."""
    binary = oof[oof[target_col].isin([0, 1])]
    y = binary[target_col].values
    p = binary["p_up"].values
    return {
        "n_oof_total": len(oof),
        "n_binary": len(binary),
        "auc": roc_auc_score(y, p),
        "acc": accuracy_score(y, (p > 0.5).astype(int)),
        "brier": brier_score_loss(y, p),
        "mean_p": float(p.mean()),
        "pos_rate": float(y.mean()),
    }


def get_feature_cols(df):
    """فیچرها = همه ستون‌های عددی به‌جز OHLCV و متادیتا."""
    meta = {
        "open", "high", "low", "close", "volume",
        "label", "exit_idx", "ret_at_exit",
        "entry_price", "exit_price", "entry_time", "exit_time",
        "elapsed_minutes", "ambiguous", "gap_through_stop", "gap_through_tp",
    }
    return [c for c in df.columns
            if c not in meta and np.issubdtype(df[c].dtype, np.number)]


if __name__ == "__main__":
    from features import build_features
    from labeling import triple_barrier_next_bar, attach_labels

    RAW_DIR = Path("data/raw")
    PROCESSED_DIR = Path("data/processed")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(RAW_DIR / "eurusd_5m.parquet")
    df = build_features(df)
    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=1.0, sl_mult=1.0)
    df = attach_labels(df, labels)

    feats = get_feature_cols(df)
    print(f"features: {len(feats)}")

    # --- تست num_leaves ---
    print("\n" + "=" * 60)
    print("Testing num_leaves ∈ {7, 15, 31}")
    print("=" * 60)
    best = None
    for nl in [7, 15, 31]:
        print(f"\n--- num_leaves={nl} ---")
        params = {"num_leaves": nl, "max_depth": 3 if nl == 7 else -1}
        oof_i = train_walk_forward(df, feats, n_folds=5, embargo=50,
                                    lgb_params=params)
        ev = evaluate_oof(oof_i)
        print(f"  OOF: auc={ev['auc']:.4f} acc={ev['acc']:.4f} "
              f"brier={ev['brier']:.4f} n_bin={ev['n_binary']:,}")
        if best is None or ev["auc"] > best[1]["auc"]:
            best = (nl, ev, oof_i)

    nl, ev, oof_best = best
    print(f"\n=== best num_leaves={nl} auc={ev['auc']:.4f} ===")

    # ذخیره OOF بهترین مدل
    oof_best.to_parquet(PROCESSED_DIR / "oof_eurusd_5m_v2.parquet")
    print(f"saved {len(oof_best):,} OOF rows")
    print(f"index: {oof_best.index.min()} -> {oof_best.index.max()}")
    print(f"label counts in OOF:\n{oof_best['label'].value_counts().sort_index()}")