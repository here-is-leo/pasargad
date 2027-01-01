"""Multi-timeframe features بدون cross-asset — برای HistData."""
import numpy as np
import pandas as pd
from features import build_features as build_base_features

META_COLS = {
    "open", "high", "low", "close", "volume",
    "label", "exit_idx", "ret_at_exit",
    "entry_price", "exit_price", "entry_time", "exit_time",
    "elapsed_minutes", "ambiguous", "gap_through_stop", "gap_through_tp",
}


def _resample_ohlc(df_5m, tf_minutes):
    rule = f"{tf_minutes}min"
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    return df_5m.resample(rule, label="left", closed="left").agg(agg).dropna()


def _higher_tf_features(df_5m, tf_minutes, prefix, target_index):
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

    out = out.shift(1)  # فقط کندل کامل‌شده‌ی قبلی
    return out.reindex(target_index, method="ffill")


def build_extended_features_mtf_only(df_5m):
    """base + MTF. بدون cross-asset."""
    df = build_base_features(df_5m)
    target_idx = df.index
    print(f"base: {len(df):,} rows, {df.shape[1]} cols")

    for tf_min, prefix in [(15, "tf15"), (30, "tf30"),
                            (60, "tf60"), (240, "tf240")]:
        mtf = _higher_tf_features(df_5m, tf_min, prefix, target_index=target_idx)
        for c in mtf.columns:
            df[c] = mtf[c].values

    before = len(df)
    df = df.dropna()
    print(f"after MTF + dropna: {len(df):,} rows "
          f"({before - len(df):,} dropped), {df.shape[1]} cols")
    return df


def select_features_v2_mtf_only(df):
    return [c for c in df.columns
            if c not in META_COLS and np.issubdtype(df[c].dtype, np.number)]


if __name__ == "__main__":
    df_5m = pd.read_parquet("data/raw_hist/eurusd_5m_hist.parquet")
    print(f"raw 5m: {len(df_5m):,} rows")
    ext = build_extended_features_mtf_only(df_5m)
    feats = select_features_v2_mtf_only(ext)
    print(f"\nrows={len(ext):,}  total_features={len(feats)}")