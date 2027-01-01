"""فیچرها و برچسب‌های فیلتر ML برای سیگنال‌های Price Action (مرحله ۳).

طبق مشخصات پروژه (§۷):
- هدف: «بازده خالص معامله مثبت بوده یا نه» — شامل تایم‌اوت؛ برچسب دقیقاً
  با SL/TP همان استراتژی (simulate_trade با هزینه‌ی کامل) و جدا برای
  Long و Short.
- فیچرها (همه فقط با داده‌ی موجود در لحظه‌ی تصمیم = بسته‌شدن کندل ماشه):
  نوع الگو، هندسه‌ی سایه/بدنه‌ی کندل ماشه، فاصله از ناحیه بر حسب ATR
  و سن ناحیه، قدرت ساختار ۴ ساعته (جهت‌گیری + فاصله‌ی swing ها بر حسب
  ATR4h)، نوسان (ATR15/ATR1h به bps)، ساعت و session، و نسبت
  spread-to-risk. «جهت سیگنال» با مدل‌های جداگانه‌ی Long/Short پوشش
  داده می‌شود (ستون ثابت داخل هر مدل حذف شد).
- هزینه‌ی spread-to-risk در لحظه‌ی تصمیم فقط با بخشِ قابل‌محاسبه
  (spread ساعت ورود + اسلیپیج + کمیسون؛ بدون swap آینده) تعریف می‌شود.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from price_action import (CONFIG, _15MIN, _1H, _4H, _completed_pos,
                          cost_pips_rt, last_confirmed, simulate_trade)

FEATURE_COLS = [
    # نوع الگو
    "is_pin", "is_engulf",
    # هندسه‌ی کندل ماشه
    "lower_wick_frac", "upper_wick_frac", "body_frac", "range_atr15",
    # ناحیه (1h)
    "zone_active", "zone_dist_atr", "zone_age_norm",
    # ساختار (4h)
    "has_trend", "trend_align", "hi_gap_atr4h", "lo_gap_atr4h",
    # نوسان
    "atr15_bps", "atr1h_bps",
    # زمان
    "hour_sin", "hour_cos", "session",
    # نسبت هزینه به ریسک
    "cost_risk",
]

META_COLS = ["time", "t_idx", "entry_idx", "direction", "close",
             "sl_level", "is_pin_raw", "is_engulf_raw"]


def _session(hour: int) -> int:
    """همان قرارداد session مخزن: 0 آسیا، 1 لندن، 2 هم‌پوشانی، 3 NY، 4 آخر."""
    if hour < 7:
        return 0
    if hour < 12:
        return 1
    if hour < 16:
        return 2
    if hour < 21:
        return 3
    return 4


def build_ml_dataset(signals: pd.DataFrame, comp: dict,
                     cfg: dict = CONFIG) -> pd.DataFrame:
    """ساخت ردیف فیچر+برچسب برای هر سیگنال.

    label = (net_R > 0) از simulate_trade (شامل تایم‌اوت و هزینه‌ها).
    جهت مدل‌سازی جداگانه، direction در ستون‌های meta حفظ می‌شود.
    """
    S = comp["starts15"]
    rows = []
    for sig in signals.itertuples():
        i = int(sig.t_idx)
        decision = S[i] + _15MIN
        o, h, l, c = comp["o15"][i], comp["h15"][i], comp["l15"][i], comp["c15"][i]
        a15 = comp["atr15"][i]

        # ── هندسه‌ی کندل ماشه ──
        rng = h - l
        if rng > 0:
            lower_wick = (min(o, c) - l) / rng
            upper_wick = (h - max(o, c)) / rng
            body_frac = abs(c - o) / rng
            range_atr15 = rng / a15 if np.isfinite(a15) and a15 > 0 else np.nan
        else:
            lower_wick = upper_wick = body_frac = np.nan
            range_atr15 = np.nan

        # ── ساختار ۴ ساعته (فقط swingهای تأییدشده تا لحظه‌ی تصمیم) ──
        pos4 = _completed_pos(comp["starts4h"], _4H, decision)
        has_trend = bool(sig.trend != 0)
        trend_align = bool(sig.trend == sig.direction)
        hi_gap = lo_gap = 0.0
        if pos4 >= 0:
            a4 = comp["atr4h"][pos4]
            sw = comp["sw4h"]
            hi2 = last_confirmed(sw["hi_confirm"], sw["hi_level"], pos4, 2)
            lo2 = last_confirmed(sw["lo_confirm"], sw["lo_level"], pos4, 2)
            if np.isfinite(a4) and a4 > 0:
                if len(hi2) == 2:
                    hi_gap = (hi2[1] - hi2[0]) / a4
                if len(lo2) == 2:
                    lo_gap = (lo2[1] - lo2[0]) / a4

        # ── زمان ──
        hour = int(pd.Timestamp(decision).hour)
        pos1 = _completed_pos(comp["starts1h"], _1H, decision)
        a1h = comp["atr1h"][pos1] if pos1 >= 0 else np.nan

        # ── نسبت هزینه به ریسک (بدون swapِ آینده‌ی نامعلوم) ──
        d_pips = abs(c - sig.sl_level) * 1e4
        est_cost = cost_pips_rt(hour, 0, cfg)   # spread(ساعت) + اسلیپیج + کمیسون
        cost_risk = est_cost / d_pips if d_pips > 0 else np.nan

        # ── برچسب: خروج معامله‌ی مجزا با همان ماشین استراتژی ──
        sim = simulate_trade(sig, comp)
        net_r = sim["net_R"]

        rows.append({
            # فیچرها
            "is_pin": float(bool(sig.is_pin)),
            "is_engulf": float(bool(sig.is_engulf)),
            "lower_wick_frac": float(lower_wick),
            "upper_wick_frac": float(upper_wick),
            "body_frac": float(body_frac),
            "range_atr15": float(range_atr15),
            "zone_active": float(bool(sig.zone_active)),
            # pandas ستون None/float را به NaN تبدیل می‌کند ⇒ sentinel با pd.notna
            "zone_dist_atr": float(sig.zone_dist_atr) if pd.notna(sig.zone_dist_atr) else 0.0,
            "zone_age_norm": float(sig.zone_age) / cfg["zone_max_age_bars"]
            if bool(sig.zone_active) and sig.zone_age >= 0 else 0.0,
            "has_trend": float(has_trend),
            "trend_align": float(trend_align),
            "hi_gap_atr4h": float(hi_gap),
            "lo_gap_atr4h": float(lo_gap),
            "atr15_bps": float(a15 / c * 1e4) if np.isfinite(a15) and c > 0 else np.nan,
            "atr1h_bps": float(a1h / c * 1e4) if np.isfinite(a1h) and c > 0 else np.nan,
            "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
            "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
            "session": float(_session(hour)),
            "cost_risk": float(cost_risk),
            # متادیتا برای فیلتر/بک‌تست
            "time": pd.Timestamp(decision) - _15MIN,   # زمان کندل سیگنال (UTC)
            "t_idx": i,
            "entry_idx": int(sig.entry_idx),
            "direction": int(sig.direction),
            "close": float(c),
            "sl_level": float(sig.sl_level),
            "is_pin_raw": bool(sig.is_pin),
            "is_engulf_raw": bool(sig.is_engulf),
            # هدف و مقدار هدف
            "net_R": float(net_r),
            "y": int(net_r > 0),
        })

    return pd.DataFrame(rows)


def split_by_side(ds: pd.DataFrame):
    """دیتاست‌های جدا برای Long و Short (طبق مشخصات §۷)."""
    return ds[ds["direction"] == 1].reset_index(drop=True), \
           ds[ds["direction"] == -1].reset_index(drop=True)
