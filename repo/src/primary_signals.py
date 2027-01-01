"""چهار primary signal ساده برای meta-labeling."""
import pandas as pd


def primary_trend_4h(df, threshold=0.0):
    """روند ۴ ساعته: long اگر ret>0، short اگر ret<0."""
    out = pd.Series(0, index=df.index)
    out[df["tf240_ret_1"] > threshold] = 1
    out[df["tf240_ret_1"] < -threshold] = -1
    return out


def primary_breakout(df, lookback=20):
    """شکست دامنه ۲۰ کندلی."""
    hi = df["high"].rolling(lookback).max().shift(1)
    lo = df["low"].rolling(lookback).min().shift(1)
    out = pd.Series(0, index=df.index)
    out[df["close"] > hi] = 1
    out[df["close"] < lo] = -1
    return out


def primary_mean_reversion(df, rsi_low=30, rsi_high=70):
    """RSI oversold/overbought."""
    out = pd.Series(0, index=df.index)
    out[df["rsi_14"] < rsi_low] = 1
    out[df["rsi_14"] > rsi_high] = -1
    return out


def primary_momentum(df, atr_mult=0.5):
    """مومنتوم ۳ کندلی نسبت به ATR."""
    thr = atr_mult * df["atr_14"]
    out = pd.Series(0, index=df.index)
    out[df["ret_3"] > thr] = 1
    out[df["ret_3"] < -thr] = -1
    return out


PRIMARIES = {
    "trend_4h": primary_trend_4h,
    "breakout_20": primary_breakout,
    "mean_rev_rsi": primary_mean_reversion,
    "momentum_3": primary_momentum,
}