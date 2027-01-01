"""Meta-labeling: یادگیری احتمال موفقیت primary signal."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score


def build_meta_target(df, primary_col="primary_direction",
                     label_col="label"):
    """
    Target: 1 اگر primary signal سودآور بود، 0 اگر نه.
    primary=+1 (long) & label=1 (TP) → 1
    primary=-1 (short) & label=0 (SL long = TP short) → 1
    در غیر این صورت 0 (فقط وقتی primary != 0 و label در {0,1})
    """
    df = df.copy()
    valid = df[primary_col].isin([-1, 1]) & df[label_col].isin([0, 1])
    meta = pd.Series(np.nan, index=df.index)
    meta.loc[valid & (df[primary_col] == 1) & (df[label_col] == 1)] = 1
    meta.loc[valid & (df[primary_col] == -1) & (df[label_col] == 0)] = 1
    meta.loc[valid & meta.isna()] = 0
    df["meta_target"] = meta
    return df


def labeled_auc(oof, target_col="meta_target", p_col="meta_p") -> float:
    """OOF AUC روی ردیف‌های برچسب‌دار (فقط TP/SL).

    فریم‌های OOF شامل ردیف‌های timeout هم هستند که هدفشان NaN است؛
    پاس‌دادن مستقیم آن‌ها به roc_auc_score در scikit-learn >= 1.3 خطای
    'Input y_true contains NaN' می‌دهد — همان کرشی که از طریق try/except
    پایپ‌لاینِ yfinance را بی‌صدا می‌کشت.
    """
    lab = oof[oof[target_col].notna()]
    if len(lab) < 2 or lab[target_col].nunique() < 2:
        raise ValueError(
            f"cannot compute AUC: {len(lab)} labeled rows, "
            f"{lab[target_col].nunique()} distinct classes"
        )
    return float(roc_auc_score(lab[target_col], lab[p_col]))


def _default_lgb():
    return {
        "objective": "binary", "metric": "auc",
        "learning_rate": 0.02, "num_leaves": 7, "max_depth": 3,
        "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.7, "reg_lambda": 5.0, "reg_alpha": 1.0,
        "n_jobs": -1, "verbose": -1, "seed": 42,
    }


def train_meta_walk_forward(df, feature_cols, target_col="meta_target",
                             n_folds=5, embargo=60, min_train_frac=0.4,
                             lgb_params=None):
    """
    Walk-forward با پیش‌بینی روی همه‌ی سیگنال‌ها (شامل timeout).
    آموزش فقط روی TP/SL (rows با meta_target notna).
    """
    from sklearn.metrics import roc_auc_score

    df = df.sort_index()
    df_labeled = df[df[target_col].notna()].copy()
    df_signals = df[df["primary_direction"].isin([-1, 1])].copy()

    n_labeled = len(df_labeled)
    start_val = int(n_labeled * min_train_frac)
    fold_size = (n_labeled - start_val) // n_folds
    print(f"labeled: {n_labeled:,}  signals: {len(df_signals):,}")
    print(f"start_val: {start_val:,}  fold_size: {fold_size:,}")

    params = _default_lgb()
    if lgb_params:
        params.update(lgb_params)

    oof = []
    for f in range(n_folds):
        vs = start_val + f * fold_size
        ve = min(vs + fold_size, n_labeled)
        te = vs - embargo
        if te <= 100 or ve <= vs:
            continue

        train = df_labeled.iloc[:te]
        val_labeled = df_labeled.iloc[vs:ve]
        if len(val_labeled) == 0:
            continue

        t_start = val_labeled.index[0]
        t_end = val_labeled.index[-1]
        val_all = df_signals[
            (df_signals.index >= t_start) & (df_signals.index <= t_end)
        ].copy()
        if len(val_all) == 0:
            continue

        dtrain = lgb.Dataset(train[feature_cols], label=train[target_col])
        model = lgb.train(params, dtrain, num_boost_round=300)

        val_all["meta_p"] = model.predict(val_all[feature_cols])
        val_all["fold"] = f
        oof.append(val_all)

        val_lab = val_all[val_all[target_col].notna()]
        if len(val_lab) > 20:
            auc = roc_auc_score(val_lab[target_col], val_lab["meta_p"])
            print(f"fold {f}: train={len(train):,} val_all={len(val_all):,} "
                  f"val_labeled={len(val_lab):,} auc={auc:.4f}")

    if not oof:
        raise RuntimeError("no valid fold")
    return pd.concat(oof).sort_index()