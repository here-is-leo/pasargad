"""ساخت فیچرها برای تایم‌فریم 5m و 15m فارکس."""
import numpy as np
import pandas as pd


# ستون‌هایی که هرگز نباید فیچر باشند (خام + هدف + متادیتا)
TARGET_AND_META_COLS = {
    "open", "high", "low", "close", "volume",
    "label", "exit_idx", "ret_at_exit",
}


def add_returns(df: pd.DataFrame, windows=(1, 3, 5, 10, 20)) -> pd.DataFrame:
    """بازده لگاریتمی در چند افق."""
    df = df.copy()
    log_close = np.log(df["close"])
    for w in windows:
        df[f"ret_{w}"] = log_close.diff(w)
    return df


def add_volatility(df: pd.DataFrame, windows=(10, 20, 50)) -> pd.DataFrame:
    """volatility rolling + ATR."""
    df = df.copy()
    df["ret_1_abs"] = df["ret_1"].abs()
    for w in windows:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()

    # ATR
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    for w in (14, 50):
        df[f"atr_{w}"] = tr.rolling(w).mean()
    df["atr_14_norm"] = df["atr_14"] / df["close"]
    return df


def add_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """RSI، فاصله از میانگین‌ها و MACD."""
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-12)
    df["rsi_14"] = 100 - 100 / (1 + rs)

    for w in (20, 50, 100):
        ma = df["close"].rolling(w).mean()
        df[f"dist_ma_{w}"] = (df["close"] - ma) / ma

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    return df


def add_range_position(df: pd.DataFrame) -> pd.DataFrame:
    """موقعیت قیمت در دامنه اخیر."""
    df = df.copy()
    for w in (20, 50):
        hi = df["high"].rolling(w).max()
        lo = df["low"].rolling(w).min()
        df[f"range_pos_{w}"] = (df["close"] - lo) / (hi - lo + 1e-12)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """ساعت و روز هفته به وقت UTC — session features."""
    df = df.copy()
    idx = df.index
    df["hour_utc"] = idx.hour
    df["dow"] = idx.dayofweek

    # session: 0=Asia, 1=London, 2=NY overlap, 3=NY, 4=off
    h = idx.hour
    session = np.where((h >= 0) & (h < 7), 0,
              np.where((h >= 7) & (h < 12), 1,
              np.where((h >= 12) & (h < 16), 2,
              np.where((h >= 16) & (h < 21), 3, 4))))
    df["session"] = session

    df["hour_sin"] = np.sin(2 * np.pi * h / 24)
    df["hour_cos"] = np.cos(2 * np.pi * h / 24)
    return df


def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """ویژگی‌های بدنه و سایه کندل."""
    df = df.copy()
    body = (df["close"] - df["open"])
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["body_ratio"] = (body / rng).fillna(0)
    df["upper_wick"] = ((df["high"] - df[["open", "close"]].max(axis=1)) / rng).fillna(0)
    df["lower_wick"] = ((df[["open", "close"]].min(axis=1) - df["low"]) / rng).fillna(0)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """پایپ‌لاین کامل ساخت فیچر. خروجی تمیز و بدون NaN."""
    df = df.copy().sort_index()
    df = add_returns(df)
    df = add_volatility(df)
    df = add_momentum(df)
    df = add_range_position(df)
    df = add_time_features(df)
    df = add_candle_features(df)
    df = df.dropna()
    return df


def select_features(df: pd.DataFrame) -> list:
    """ستون‌های فیچر — با حذف صریح OHLCV و ستون‌های هدف/متادیتا."""
    return [c for c in df.columns if c not in TARGET_AND_META_COLS]


if __name__ == "__main__":
    from pathlib import Path
    RAW_DIR = Path("data/raw")
    df = pd.read_parquet(RAW_DIR / "eurusd_5m.parquet")
    feats = build_features(df)
    cols = select_features(feats)
    print(f"rows={len(feats):,} features={len(cols)}")
    print(cols)