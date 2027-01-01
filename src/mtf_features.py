"""Multi-timeframe feature builders shared by the 1h and 4h pipelines.

Extracted from seven semantically identical inline copies (three
add_mtf_1h_features in pipeline_1h_old / train_1h_final /
holdout_1h_test, four add_mtf_4h_features in pipeline_4h /
pipeline_4h_old / save_model_4h / meta_value_test). Verified identical
by AST + unified-diff before extraction — the only differences were
docstrings and line wrapping.
"""
import numpy as np
import pandas as pd

from features import build_features as build_base_features


def add_mtf_1h_features(df_1h):
    """Base features + 4h/1d/3d MTF (completed higher-TF candles only)."""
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


def add_mtf_4h_features(df_4h):
    """Base features + 12h/1d/2d MTF (completed higher-TF candles only)."""
    df = build_base_features(df_4h)

    def resample_htf(tf_min):
        agg = {"open": "first", "high": "max",
               "low": "min", "close": "last"}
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
