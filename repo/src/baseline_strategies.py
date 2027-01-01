"""سه استراتژی پایه برای آزمایش اختیاری §۸-۱ (مشخصات: p4a-protocol).

پرامپت فقط نام سه استراتژی را داده؛ مشخصات عملیاتی زیر قبل از هر اجرا
ثبت شده و بعد از دیدن نتایج تغییر نمی‌کنند. هر سه از همان ماشین
معامله‌ی پروژه استفاده می‌کنند (ورود open کندل بعدی؛ SL/TP/تایم‌اوت/گپ؛
حل ۱ دقیقه‌ای؛ هزینه‌ی ساعتی + swap؛ بک‌تست ترتیبی تک‌پوزیشن):
- SL = 1×ATR(14) پانزده‌دقیقه‌ای از close کندل سیگنال؛ TP = 2R (tp_rr=2)؛
  حداکثر نگهداری ۱۲ ساعت — یعنی همان مدیریت عمومی pre-registered.

مشخصات ورودها (فقط با داده‌ی بسته‌شده در لحظه‌ی تصمیم):
1) trend_daily — روند روزانه (Donchian): عبور close کندل 15m از
   بیشینه/کمینه‌ی ۲۰ روز-معاملاتی قبل (سطح دیروز؛ فقط گذارها).
2) london_break — شکست لندن: بازه‌ی آسیا = کندل‌های [00:00,07:00) UTC
   همان روز؛ در پنجره‌ی [07:00,12:00) اولین close بالای سقف آسیا →
   long، اولین close زیر کف آسیا → short (هر جهت حداکثر یک‌بار در روز).
3) mean_reversion — RSI(2) پانزده‌دقیقه‌ای (میانگین غلط‌های ۲-تایی مثل
   RSI مخزن): ورود به ناحیه‌ی <10 → long، >90 → short (فقط گذارها).

پرچم pattern در معاملات این سه استراتژی مقدار «random» می‌گیرد (برچسبِ
سازی‌شده‌ی simulate_trade برای ورود غیر-الگویی؛ صرفاً نمایشی).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from price_action import CONFIG, resample_ohlc

_ATR = CONFIG["atr_len"]


def daily_frame(df_1m: pd.DataFrame) -> pd.DataFrame:
    """کندل‌های روزانه از 1m (روزهای تقویمی دارای داده = روز-معاملاتی).

    ایندکس خروجی به UTC-naive نرمال می‌شود تا با starts15 (tz-naive)
    هم‌راستا باشد.
    """
    daily = resample_ohlc(df_1m, "1D")
    if getattr(daily.index, "tz", None) is not None:
        daily.index = daily.index.tz_convert("UTC").tz_localize(None)
    return daily


def _base_row(i: int, direction: int, comp: dict) -> dict:
    a15 = comp["atr15"][i]
    close = float(comp["c15"][i])
    return {
        "t_idx": i,
        "time": comp["starts15"][i],
        "entry_idx": i + 1,
        "direction": direction,
        "close": close,
        "sl_level": close - direction * float(a15),   # SL = 1×ATR15
        "atr15": float(a15),
        "is_pin": False,
        "is_engulf": False,
    }


def trend_daily_signals(comp: dict, daily: pd.DataFrame,
                        lookback: int = 20) -> pd.DataFrame:
    """گذارِ close کندل 15m از سطح Donchian دیروز (بدون نگاه به آینده)."""
    hi20 = daily["high"].rolling(lookback).max().shift(1)   # مقادیر تا دیروز
    lo20 = daily["low"].rolling(lookback).min().shift(1)
    dates = pd.Series(comp["starts15"]).dt.normalize()
    levels = pd.DataFrame({"hi": hi20, "lo": lo20}).dropna()
    mapped = levels.reindex(dates.values, method="ffill")

    c = comp["c15"]
    hi_v = mapped["hi"].values
    lo_v = mapped["lo"].values
    above = (c > hi_v)
    below = (c < lo_v)

    rows = []
    state = 0          # 0=خارج، +1=بالا، -1=پایین
    for i in range(comp["n15"]):
        if not np.isfinite(comp["atr15"][i]) or not np.isfinite(hi_v[i]):
            continue
        if i + 1 >= comp["n15"]:
            break
        if state != 1 and above[i]:
            rows.append(_base_row(i, 1, comp))
            state = 1
        elif state != -1 and below[i]:
            rows.append(_base_row(i, -1, comp))
            state = -1
    return pd.DataFrame(rows)


def london_break_signals(comp: dict) -> pd.DataFrame:
    """شکست بازه‌ی آسیا در پنجره‌ی لندن؛ هر جهت حداکثر یک سیگنال در روز."""
    S = pd.Series(comp["starts15"])
    dates = S.dt.normalize().values
    hours = S.dt.hour.values + S.dt.minute.values / 60.0
    c = comp["c15"]
    rows = []
    day_start = 0
    n = comp["n15"]
    for d_end in range(1, n + 1):
        if d_end == n or dates[d_end] != dates[day_start]:
            asian = [
                k for k in range(day_start, d_end)
                if 0.0 <= hours[k] < 7.0
            ]
            if asian:
                a_hi = max(comp["h15"][k] for k in asian)
                a_lo = min(comp["l15"][k] for k in asian)
                fired_long = fired_short = False
                for k in range(day_start, d_end):
                    if not (7.0 <= hours[k] < 12.0):
                        continue
                    if not np.isfinite(comp["atr15"][k]) or k + 1 >= n:
                        continue
                    if not fired_long and c[k] > a_hi:
                        rows.append(_base_row(k, 1, comp))
                        fired_long = True
                    elif not fired_short and c[k] < a_lo:
                        rows.append(_base_row(k, -1, comp))
                        fired_short = True
                    if fired_long and fired_short:
                        break
            day_start = d_end
    return pd.DataFrame(rows)


def mean_reversion_signals(comp: dict, lo: float = 10.0,
                           hi: float = 90.0) -> pd.DataFrame:
    """ورود به نواحی اشباع RSI(2) پانزده‌دقیقه‌ای (فقط گذارها)."""
    delta = pd.Series(comp["c15"]).diff()
    gain = delta.clip(lower=0).rolling(2).mean()
    loss = (-delta.clip(upper=0)).rolling(2).mean()
    rsi = 100 - 100 / (1 + gain / (loss + 1e-12))
    rsi = rsi.values

    rows = []
    prev_lo = prev_hi = False
    for i in range(comp["n15"]):
        if not np.isfinite(comp["atr15"][i]) or not np.isfinite(rsi[i]) \
                or i + 1 >= comp["n15"]:
            prev_lo = rsi[i] < lo if np.isfinite(rsi[i]) else False
            prev_hi = rsi[i] > hi if np.isfinite(rsi[i]) else False
            continue
        cur_lo = rsi[i] < lo
        cur_hi = rsi[i] > hi
        if cur_lo and not prev_lo:
            rows.append(_base_row(i, 1, comp))
        elif cur_hi and not prev_hi:
            rows.append(_base_row(i, -1, comp))
        prev_lo, prev_hi = cur_lo, cur_hi
    return pd.DataFrame(rows)


STRATEGY_PRIORITY = {"pa_l2": 0, "trend_daily": 1, "london_break": 2,
                     "mean_reversion": 3}


def combine_books(streams: dict) -> pd.DataFrame:
    """ادغام زمانی چند جریان سیگنال برای پورتفوی تک‌پوزیشنی.

    ترتیب در تساویِ زمان ورود: pa_l2 → trend_daily → london_break →
    mean_reversion (ثبت‌شده در پروتکل).
    """
    frames = []
    for name, sigs in streams.items():
        if len(sigs) == 0:
            continue
        f = sigs.copy()
        f["strategy"] = name
        f["priority"] = STRATEGY_PRIORITY[name]
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    return merged.sort_values(
        ["entry_idx", "priority"], kind="mergesort"
    ).reset_index(drop=True)
