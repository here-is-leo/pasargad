"""فیچرهای multi-timeframe + cross-asset."""
import numpy as np
import pandas as pd
from pathlib import Path
from features import build_features as build_base_features

RAW_DIR = Path("data/raw")

META_COLS = {
    "open", "high", "low", "close", "volume",
    "label", "exit_idx", "ret_at_exit",
    "entry_price", "exit_price", "entry_time", "exit_time",
    "elapsed_minutes", "ambiguous", "gap_through_stop", "gap_through_tp",
}


def _resample_ohlc(df_5m, tf_minutes):
    rule = f"{tf_minutes}min"
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    out = df_5m.resample(rule, label="left", closed="left").agg(agg)
    return out.dropna()


def _higher_tf_features(df_5m, tf_minutes, prefix, target_index):
    """HTF features که به target_index (ایندکس df اصلی) reindex می‌شوند."""
    htf = _resample_ohlc(df_5m, tf_minutes)
    if len(htf) < 30:
        return pd.DataFrame(index=target_index)

    log_c = np.log(htf["close"])
    out = pd.DataFrame(index=htf.index)
    out[f"{prefix}_ret_1"] = log_c.diff(1)
    out[f"{prefix}_ret_3"] = log_c.diff(3)
    out[f"{prefix}_vol_20"] = log_c.diff(1).rolling(20).std()
    ma20 = htf["close"].rolling(20).mean()
    out[f"{prefix}_dist_ma_20"] = (htf["close"] - ma20) / ma20
    hi = htf["high"].rolling(20).max()
    lo = htf["low"].rolling(20).min()
    out[f"{prefix}_range_pos"] = (htf["close"] - lo) / (hi - lo + 1e-12)

    # shift(1): فقط کندل HTF کامل‌شده‌ی قبلی استفاده شود
    out = out.shift(1)

    # ← reindex به target_index (ایندکس df اصلی)
    return out.reindex(target_index, method="ffill")


def build_extended_features(df_5m, raw_dir=RAW_DIR):
    """base + multi-timeframe + cross-asset. همه روی df.index هم‌تراز می‌شوند."""
    # 1) base features (شامل dropna — warmup حذف می‌شود)
    df = build_base_features(df_5m)
    target_idx = df.index
    print(f"base: {len(df):,} rows, {df.shape[1]} cols")

    # 2) multi-timeframe — reindex به target_idx
    for tf_min, prefix in [(15, "tf15"), (30, "tf30"), (60, "tf60"), (240, "tf240")]:
        mtf = _higher_tf_features(df_5m, tf_min, prefix, target_index=target_idx)
        for c in mtf.columns:
            df[c] = mtf[c].values

    # 3) cross-asset — reindex به target_idx
    eurusd_log_ret_1 = np.log(df["close"]).diff(1)
    for name in ["gbpusd", "usdjpy", "eurgbp", "dxy"]:
        path = raw_dir / f"{name}_5m.parquet"
        if not path.exists():
            print(f"WARN: {path} missing, skipping {name}")
            continue
        cross = pd.read_parquet(path)
        cross = cross.reindex(target_idx, method="ffill")   # ← target_idx نه df_5m.index
        log_c = np.log(cross["close"])
        df[f"x_{name}_ret_1"] = log_c.diff(1).values
        df[f"x_{name}_ret_3"] = log_c.diff(3).values
        df[f"x_{name}_ret_6"] = log_c.diff(6).values
        df[f"x_{name}_vol_20"] = log_c.diff(1).rolling(20).std().values
        if name == "dxy":
            df["x_dxy_corr_20"] = log_c.diff(1).rolling(20).corr(
                eurusd_log_ret_1
            ).values

    before = len(df)
    df = df.dropna()
    print(f"after all features + dropna: {len(df):,} rows ({before - len(df):,} dropped), {df.shape[1]} cols")
    return df


def select_features_v2(df):
    return [c for c in df.columns
            if c not in META_COLS and np.issubdtype(df[c].dtype, np.number)]


if __name__ == "__main__":
    df_5m = pd.read_parquet(RAW_DIR / "eurusd_5m.parquet")
    ext = build_extended_features(df_5m)
    feats = select_features_v2(ext)
    print(f"\nrows={len(ext):,}  total_features={len(feats)}")
    print(feats)