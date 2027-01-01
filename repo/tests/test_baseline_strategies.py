"""Tests for the §8-1 baseline strategies (src/baseline_strategies.py).

Trigger semantics on hand-built frames: transition-only emission,
completed-data-only levels, per-day uniqueness, RSI(2) zones, and the
chronological combination with priority tie-break.
"""
import numpy as np
import pandas as pd
import pytest

from baseline_strategies import (combine_books, daily_frame,
                                 london_break_signals,
                                 mean_reversion_signals,
                                 trend_daily_signals)


def _comp_15m(start, n, closes, atr=0.0010, highs=None, lows=None):
    idx = pd.date_range(start, periods=n, freq="15min")
    c = np.asarray(closes, dtype=float)
    h = highs if highs is not None else c + 0.0002
    l = lows if lows is not None else c - 0.0002
    o = c.copy()
    return {
        "n15": n,
        "starts15": idx.values,
        "o15": o, "h15": np.asarray(h, dtype=float),
        "l15": np.asarray(l, dtype=float), "c15": c,
        "atr15": np.full(n, atr),
    }


def test_daily_frame_index_is_naive_utc():
    idx = pd.date_range("2024-01-01", periods=3 * 1440, freq="1min",
                        tz="UTC")
    p = np.full(len(idx), 1.0)
    df1m = pd.DataFrame({"open": p, "high": p, "low": p, "close": p},
                        index=idx)
    d = daily_frame(df1m)
    assert getattr(d.index, "tz", None) is None
    assert len(d) == 3


def test_trend_daily_transition_only_and_no_lookahead():
    # ۲۵ روز تخت + روز ۲۶: close از سقف ۲۰روزه عبور می‌کند و بالا می‌ماند
    n = 26 * 96
    closes = np.full(n, 1.0700)
    # روز ۲۶ (از کندل 25*96): شیب صعودی بالای سطح 1.0700
    for k in range(25 * 96, n):
        closes[k] = 1.0700 + 0.0001 * (k - 25 * 96 + 1)

    comp = _comp_15m("2024-01-01", n, closes)
    # روزانه‌ی واقعی از همین closes: با resample نمی‌سازیم چون comp دستی
    # است؛ فریم روزانه هم‌ساخت می‌سازیم
    daily = pd.DataFrame({
        "open": np.full(26, 1.0700),
        "high": np.full(26, 1.0700),
        "low": np.full(26, 1.0700),
        "close": np.full(26, 1.0700),
    }, index=pd.date_range("2024-01-01", periods=26, freq="1D"))
    # روز ۲۶ سقف بالاتر — اما سطح Donchian «دیروز» است
    daily.loc[daily.index[25], "high"] = 1.0726

    sigs = trend_daily_signals(comp, daily, lookback=20)
    # اولین close بالای 1.0700 (سطح تا روز ۲۵) ⇒ یک گذار long
    first_close_above = 25 * 96  # اولین کندل روز ۲۶ (1.0701 > 1.0700)
    assert len(sigs) == 1
    assert sigs.iloc[0]["t_idx"] == first_close_above
    assert sigs.iloc[0]["direction"] == 1
    # SL = close − 1×ATR
    assert sigs.iloc[0]["sl_level"] == pytest.approx(1.0701 - 0.0010)


def test_trend_daily_uses_yesterday_level_only():
    """اگر فقط «امروز» سقف بالا برود (و دیگری‌ها تخت)، سطح Donchian دیروز
    همان تخت است — عبور امروز مجاز است؛ برعکس: نباید سطح امروز استفاده شود."""
    n = 26 * 96
    closes = np.full(n, 1.0700)
    for k in range(25 * 96, n):
        closes[k] = 1.0750 + 0.0001 * (k - 25 * 96)   # بسیار بالاتر از همه
    comp = _comp_15m("2024-01-01", n, closes)
    daily = pd.DataFrame({
        "open": np.full(26, 1.0700), "high": np.full(26, 1.0700),
        "low": np.full(26, 1.0700), "close": np.full(26, 1.0700),
    }, index=pd.date_range("2024-01-01", periods=26, freq="1D"))
    daily.loc[daily.index[25], "high"] = 1.1000      # سقفِ امروزِ بزرگ
    sigs = trend_daily_signals(comp, daily, lookback=20)
    # سطح دیروز = 1.0700 ⇒ اولین close آن‌طرف emitted می‌شود
    assert len(sigs) >= 1
    assert sigs.iloc[0]["direction"] == 1


def test_london_break_once_per_day_and_direction():
    n = 96
    closes = np.full(n, 1.0700)
    # آسیا [00:00,07:00): کندل‌های 0..27؛ سقف 1.0702/کف 1.0698 با high/low
    highs = np.full(n, 1.0702)
    lows = np.full(n, 1.0698)
    # 08:00 → کندل 32: close بالای سقف آسیا؛ و بعد چند close بالاتر دیگر
    for k in range(32, 40):
        closes[k] = 1.0706
        highs[k] = 1.0708
    comp = _comp_15m("2024-01-02", n, closes, highs=highs, lows=lows)
    sigs = london_break_signals(comp)
    assert len(sigs) == 1
    assert sigs.iloc[0]["t_idx"] == 32
    assert sigs.iloc[0]["direction"] == 1


def test_london_break_no_signal_inside_asian_window():
    n = 96
    closes = np.full(n, 1.0700)
    closes[10] = 1.0710            # 02:30 — داخل پنجره‌ی آسیا
    comp = _comp_15m("2024-01-02", n, closes)
    assert len(london_break_signals(comp)) == 0


def test_mean_reversion_zone_entry_transitions():
    n = 130
    closes = np.full(n, 1.0700)
    # ناحیه‌ی خنثی از کندل ۱: جابجایی متناوب ⇒ RSI2 ≈ 50 (بدون دلتای صفر)
    for k in range(1, 50):
        closes[k] = 1.0700 + (0.00005 if k % 2 == 0 else -0.00005)
    # سه کندل نزولی تند → RSI2 → 0: گذار به ناحیه‌ی <10 در کندل ۵۰
    for k in (50, 51, 52):
        closes[k] = 1.0700 - 0.0020 * (k - 49)
    # پلاتوی نوسانی حول کف (تخت ⇒ RSI مصنوعی ۰) ⇒ خروج از ناحیه
    for k in range(53, 120):
        closes[k] = closes[52] + (0.00005 if k % 2 == 0 else -0.00005)
    # دو کندل رشد تند → RSI2 → ~100: گذار به ناحیه‌ی >90 در کندل ۱۲۰
    for k in (120, 121):
        closes[k] = closes[118] + 0.0020 * (k - 119)
    # ادامه‌ی نوسانی ⇒ بدون گذار جدید
    for k in range(122, n):
        closes[k] = closes[121] + (0.00005 if k % 2 == 0 else -0.00005)
    comp = _comp_15m("2024-01-02", n, closes)
    sigs = mean_reversion_signals(comp)
    longs = list(sigs[sigs["direction"] == 1]["t_idx"])
    shorts = list(sigs[sigs["direction"] == -1]["t_idx"])
    assert longs == [50]
    assert shorts == [120]


def test_combine_books_priority_tie_break():
    a = pd.DataFrame([{"t_idx": 10, "entry_idx": 11, "direction": 1,
                       "time": 0, "close": 1.0, "sl_level": 0.9,
                       "is_pin": False, "is_engulf": False}])
    b = pd.DataFrame([{"t_idx": 10, "entry_idx": 11, "direction": -1,
                       "time": 0, "close": 1.0, "sl_level": 1.1,
                       "is_pin": False, "is_engulf": False}])
    c = pd.DataFrame([{"t_idx": 5, "entry_idx": 6, "direction": 1,
                       "time": 0, "close": 1.0, "sl_level": 0.9,
                       "is_pin": False, "is_engulf": False}])
    merged = combine_books({"mean_reversion": b, "pa_l2": a,
                            "london_break": c})
    assert list(merged["strategy"]) == ["london_break", "pa_l2",
                                        "mean_reversion"]
