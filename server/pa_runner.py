"""اجرای سیگنال Price Action روی داده‌ی زنده — کارنامه‌ی پژوهشی §۱۰.

وظایف (طبق مرحله‌ی ۵ مشخصات پروژه):
- ثبت خودکار همه‌ی سیگنال‌های تازه‌ی PA با «دلیل» (الگو، جهت ساختار ۴h،
  ناحیه) در دفتر append-only؛ بدون حذف یا ویرایش باخت‌ها.
- تعیین تکلیف نتایج: هر سیگنال ثبت‌شده با همان ماشین استراتژی
  (simulate_trade) به محض مشاهده‌ی خروج حل می‌شود؛ نتیجه فقط یک‌بار
  نوشته می‌شود.
- قواعد توقف: داده‌ی کهنه (کندل آخر > STALE_MINUTES دقیقه)، سقف ضرر
  روزانه (مجموع R خالص خروج‌های امروز ≤ DAILY_LOSS_LIMIT_R). پایش
  spread بدون فید bid/ask ممکن نیست و صادقانه «غیرقابل‌اندازه‌گیری»
  ثبت می‌شود (yfinance فقط mid می‌دهد؛ جعل نمی‌کنیم).

این یک پایانه‌ی پژوهش است، نه سیگنال معامله: هیچ استراتژی‌ای در
مراحل ۲–۴ مزیت تأییدشده نشان نداد؛ سیگنال‌ها صرفاً برای پرونده‌ی
paper trading ثبت و حل می‌شوند.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sys import path as syspath
syspath.append(str(Path(__file__).parent.parent / "src"))

from price_action import (CONFIG, build_components_from_15m,
                          generate_signals, simulate_trade)
import storage
from settings import (DAILY_LOSS_LIMIT_R, STALE_MINUTES, PA_SYMBOL,
                      PA_INTERVAL, PA_PERIOD)

_LAST_BAR_AT = None          # برای /health (فقط نمایش)
_HALT_STATE = {"date": None, "halted": False, "reason": None}


def _fetch_15m(period=PA_PERIOD, cache_seconds=60):
    """دریافت کندل‌های 15m از yfinance (کندل ناقص آخر حذف می‌شود)."""
    import yfinance as yf
    now = time.time()
    if _fetch_15m._cache is not None and now - _fetch_15m._ts < cache_seconds:
        return _fetch_15m._cache
    raw = yf.download(PA_SYMBOL, interval=PA_INTERVAL, period=period,
                      progress=False, auto_adjust=False, repair=False)
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns={"Open": "open", "High": "high", "Low": "low",
                              "Close": "close", "Volume": "volume"})
    raw.index = pd.to_datetime(raw.index, utc=True)
    raw.index.name = "timestamp"
    raw = raw[["open", "high", "low", "close"]].dropna()
    raw = raw[~raw.index.duplicated(keep="first")]
    raw = raw[raw["high"] > raw["low"]].sort_index()
    # حذف کندل ناقص آخر: اگر کندل آخر همین الان شروع شده هنوز بسته نشده
    now_utc = pd.Timestamp.now(tz="UTC")
    if len(raw) and raw.index[-1] + pd.Timedelta(minutes=15) > now_utc:
        raw = raw.iloc[:-1]
    _fetch_15m._cache = raw
    _fetch_15m._ts = now
    return raw


_fetch_15m._cache = None
_fetch_15m._ts = 0.0


def staleness_minutes(df15) -> float:
    """سنِ آخرین کندل کامل‌شده (دقیقه)؛ None یعنی داده‌ای نیست."""
    if df15 is None or len(df15) == 0:
        return None
    last_close = df15.index[-1] + pd.Timedelta(minutes=15)
    return (pd.Timestamp.now(tz="UTC") - last_close).total_seconds() / 60.0


def _row_to_sig(row, comp):
    """تبدیل ردیف DB به شکل موردنیاز simulate_trade."""
    t = pd.Timestamp(row["signal_time"])
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    pos = int(np.searchsorted(comp["starts15"], np.datetime64(t), side="left"))
    if pos >= comp["n15"]:
        return None
    pattern = row.get("pattern") or ""
    direction = 1 if (row.get("action") or "").upper() == "LONG" else -1
    sig = SimpleNamespace(
        t_idx=pos,
        entry_idx=pos + 1,
        direction=direction,
        close=float(row["entry_ref"]),
        sl_level=float(row["sl_level"]),
        is_pin=("pin" in pattern),
        is_engulf=("engulf" in pattern),
    )
    return sig


def _today_key():
    return datetime.now(timezone.utc).date().isoformat()


def _refresh_daily_halt():
    """سقف ضرر روزانه: اگر مجموع R خالص خروج‌های امروز به حد رسیده،
    ثبتِ fire برای بقیه‌ی روز متوقف می‌شود (سیگنال‌ها صرفاً ثبت می‌شوند)."""
    today = _today_key()
    if _HALT_STATE["date"] != today:
        _HALT_STATE.update(date=today, halted=False, reason=None)
    if _HALT_STATE["halted"]:
        return True
    rows = storage.track_record()
    sum_today = 0.0
    conn_rows = [r for r in storage.recent_signals(limit=1000)
                 if r.get("exit_time") and r["exit_time"][:10] == today
                 and r.get("net_R") is not None]
    sum_today = sum(r["net_R"] for r in conn_rows)
    if conn_rows and sum_today <= DAILY_LOSS_LIMIT_R:
        _HALT_STATE.update(halted=True,
                           reason=f"daily_loss_limit ({sum_today:.2f}R <= "
                                  f"{DAILY_LOSS_LIMIT_R}R)")
        return True
    return False


def generate_and_log() -> dict:
    """یک چرخه‌ی تولید: سیگنال‌های تازه‌ی PA را ثبت می‌کند.

    سیگنال «تازه» = ماشه روی آخرین کندل کامل‌شده (age==0) — همان
    تعریف واحد فاز ۱. هر سیگنال با زمینه‌ی کامل (دلیل) log می‌شود؛
    در حالت توقف (کهنگی/سقف ضرر) fire=False و halted=1 ثبت می‌شود.
    """
    global _LAST_BAR_AT
    df15 = _fetch_15m()
    if len(df15) < 200:
        return {"error": "insufficient data", "rows": len(df15)}
    stale = staleness_minutes(df15)
    _LAST_BAR_AT = str(df15.index[-1])
    if stale is not None and stale > STALE_MINUTES:
        return {"error": "stale_data", "stale_minutes": round(stale, 1),
                "last_bar": _LAST_BAR_AT}

    comp = build_components_from_15m(df15, CONFIG)
    # مسیر زنده: سیگنالِ آخرین کندل کامل‌شده مستقیماً با اجزا ساخته
    # می‌شود (generate_signals برای فریم 1m است؛ اجزا یکسان‌اند).
    from price_action import _signal_row
    trig = comp["trig"]
    bull = (trig["pin_bull"] | trig["eng_bull"]) & ~(trig["pin_bear"] | trig["eng_bear"])
    bear = (trig["pin_bear"] | trig["eng_bear"]) & ~(trig["pin_bull"] | trig["eng_bull"])
    i = comp["n15"] - 1
    row = None
    if bull[i]:
        row = _signal_row(int(i), 1, comp)
    elif bear[i]:
        row = _signal_row(int(i), -1, comp)
    if row is None:
        return {"timestamp": str(pd.Timestamp(comp["starts15"][-1])),
                "signal": None, "reason": "no trigger on last candle"}

    halted = _refresh_daily_halt()
    pattern = ("pin+engulf" if row["is_pin"] and row["is_engulf"]
               else "pin" if row["is_pin"] else "engulf")
    atr = row["atr15"]
    d = abs(row["close"] - row["sl_level"])
    tp_level = row["close"] + row["direction"] * CONFIG["tp_rr"] * d
    sig_dict = {
        "timestamp": str(pd.Timestamp(row["time"])),
        "action": "LONG" if row["direction"] == 1 else "SHORT",
        "p_success": None,
        "threshold": None,
        "fire": 0 if halted else 1,
        "reason": (f"halted:{_HALT_STATE['reason']}" if halted else "pa_signal"),
        "last_close": row["close"],
        "strategy": "pa_l2",
        "pattern": pattern,
        "trend": int(row["trend"]),
        "dir_ok": int(row["dir_ok"]),
        "zone_ok": int(row["zone_ok"]),
        "zone_active": int(row["zone_active"]),
        "zone_level": row["zone_level"],
        "zone_dist_atr": row["zone_dist_atr"],
        "atr": atr,
        "entry_ref": row["close"],
        "sl_level": row["sl_level"],
        "tp_level": tp_level,
        "risk_pips": d * 1e4,
        "halted": int(halted),
    }
    inserted = storage.log_signal(sig_dict)
    return {"signal": sig_dict, "inserted": inserted}


def resolve_open() -> dict:
    """تعیین تکلیف سیگنال‌های باز با داده‌ی موجود.

    فقط خروج‌های «کاملاً مشاهده‌شده» ثبت می‌شوند: اگر پنجره‌ی ۱۲ ساعته
    هنوز تمام نشده و برخوردی رخ نداده، سیگنال باز می‌ماند (تایم‌اوت
    زودرس ممنوع). نتیجه فقط یک‌بار نوشته می‌شود (append-only).
    """
    df15 = _fetch_15m()
    if len(df15) < 200:
        return {"error": "insufficient data"}
    comp = build_components_from_15m(df15, CONFIG)
    last_close = pd.Timestamp(comp["starts15"][-1]) + pd.Timedelta(minutes=15)

    opened = resolved = 0
    for row in storage.open_signals(limit=500):
        sig = _row_to_sig(row, comp)
        if sig is None or sig.entry_idx >= comp["n15"]:
            continue                      # کندل ورود هنوز نیامده
        sim = simulate_trade(sig, comp)
        exit_t = pd.Timestamp(sim["exit_time"])
        if exit_t > last_close:
            continue                      # خروج هنوز کاملاً مشاهده نشده
        if sim["exit_reason"] == "timeout":
            # تایم‌اوت واقعی فقط وقتی کندل ۴۸م داخل پنجره دیده شده
            exit_idx = int(np.searchsorted(
                comp["starts15"], np.datetime64(exit_t - pd.Timedelta(minutes=15)),
                side="right")) - 1
            if exit_idx - sig.entry_idx < CONFIG["max_hold_hours"] * 4 - 1:
                continue                  # هنوز در پنجره است؛ باز بمان
        ok = storage.resolve_signal(
            row["id"], sim["exit_reason"], sim["exit_time"],
            sim["exit"], sim["gross_R"], sim["net_R"])
        resolved += 1 if ok else 0
        opened += 1
    return {"open_seen": opened, "resolved": resolved,
            "last_bar": str(df15.index[-1])}


def pa_state() -> dict:
    """وضعیت برای /health: کهنگی، توقف روزانه، محدودیت‌ها."""
    df15 = _fetch_15m()
    stale = staleness_minutes(df15)
    halted = _refresh_daily_halt()
    return {
        "last_bar": _LAST_BAR_AT,
        "stale_minutes": None if stale is None else round(stale, 1),
        "stale": bool(stale is not None and stale > STALE_MINUTES),
        "daily_halt": _HALT_STATE["halted"],
        "daily_halt_reason": _HALT_STATE["reason"],
        "daily_loss_limit_r": DAILY_LOSS_LIMIT_R,
        "stale_minutes_limit": STALE_MINUTES,
        "spread_monitor": "unavailable: yfinance provides mid only",
    }
