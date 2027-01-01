"""استراتژی Price Action بدون ML — مرحله ۲ پروژه Pasargad.

ساختار بازار (4h) + ناحیه (1h) + ماشه (15m)؛ بدون هیچ یادگیری یا
تنظیم پارامتر. همه‌ی اعداد پیش‌ثبت‌شده‌اند (experiments.csv: p2-protocol)
و بعد از دیدن نتایج تغییر نمی‌کنند.

قواعد (مشخصات پروژه، بخش ۶):
- swing high/low: اکسترمم بالاتر/پایین‌تر از ۳ کندل قبل و ۳ کندل بعد؛
  هر swing فقط بعد از بسته‌شدن سومین کندلِ بعدی «تأییدشده» است.
- روند ۴ ساعته: دو swing آخرِ سقف و کف، هر دو بالاتر (صعودی) یا هر دو
  پایین‌تر (نزولی)؛ غیر از این: آن جهت مجاز نیست.
- ناحیه (1h): آخرین swing تأییدشده‌ای که با close شکسته شده (سقفِ شکسته =
  ناحیه‌ی حمایتی برای خرید، کفِ شکسته = ناحیه‌ی مقاومتی برای فروش)؛
  فعال تا ۴۸ کندل ۱ ساعته یا ابطال با close آن‌طرفِ سطح به بیش از
  0.5×ATR(14) یک‌ساعته. تفسیر «آخرین swing شکسته»: در لحظه‌ی عبور close،
  آخرین swing تأییدشده‌ی همان جهت (در حالت فعال، فقط swing جدیدتر نواحی
  را به‌روز می‌کند).
- ماشه (15m): pin bar (سایه ≥60٪ طول کندل، بدنه ≤30٪، شکست کف/سقف ۲۰
  کندل قبل) یا engulfing سخت‌گیرانه (بدنه‌ی فعلی به‌طور اکید کل بدنه‌ی
  قبلی را بپوشاند). ماشه‌ی متناقض (الگوی صعودی و نزولی هم‌زمان) رد می‌شود.
- SL: پشت کف/سقف کندل ماشه و آخرین swing تأییدشده‌ی 15m، به‌علاوه/منهای
  0.1×ATR(14) پانزده‌دقیقه‌ای؛ TP: دو برابر ریسک از قیمت ورود؛ حداکثر
  نگهداری ۱۲ ساعت (=۴۸ کندل 15m)؛ بسته‌شدن اجباری قبل از گپ ≥۸ ساعت
  (آخر هفته/تعطیلات).
- ورود در open کندل بعدی؛ کندلی که هم TP و هم SL را می‌زند با داده‌ی
  ۱ دقیقه حل می‌شود و اگر حل نشد SL حساب می‌شود؛ خروج گپی در open.
- هزینه: spread وابسته به ساعتِ ورود (UTC، جدول پایین) + slippage دو
  طرف + commission رفت‌وبرگشت + swap به‌ازای هر رول‌اور 21:00 UTC.
  داده‌ی HistData برآورد Bid است؛ مدل هزینه، عبور از bid/ask را پوشش
  می‌دهد. حساسیت هزینه در اسکریپت ارزیابی (1 تا 3 bps) گزارش می‌شود.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import profit_factor  # تعریف واحد PF (مرحله ۱)
from histdata_time import parse_histdata_timestamps

# ══════════════════════════════════════════════════════════════════
# پیکربندی پیش‌ثبت‌شده — قبل از هر تست؛ بعد از نتایج تغییر نمی‌کند
# ══════════════════════════════════════════════════════════════════
CONFIG = {
    "swing_k": 3,               # کندل قبل/بعد برای swing (تأیید: +3)
    "zone_atr_mult": 0.5,       # نوار ناحیه و آستانه‌ی ابطال (×ATR14 یک‌ساعته)
    "zone_max_age_bars": 48,    # عمر ناحیه به کندل ۱ ساعته
    "pin_shadow_frac": 0.60,    # حداقل سایه / طول کندل
    "pin_body_frac": 0.30,      # حداکثر بدنه / طول کندل
    "pin_lookback": 20,         # شکست کف/سقف n کندل قبل
    "sl_atr_buffer": 0.10,      # بافر SL (×ATR14 پانزده‌دقیقه‌ای)
    "tp_rr": 2.0,               # TP = 2 برابر ریسک از ورود
    "max_hold_hours": 12.0,     # = 48 کندل 15m
    "gap_close_hours": 8.0,     # بسته‌شدن اجباری قبل از گپ ≥ ۸ ساعت
    "atr_len": 14,
    # spread رفت‌وبرگشت به پیپ، بر حسب ساعت UTC ورود — برآورد ECN خرده‌فروشی
    "spread_by_hour": {
        0: 0.8, 1: 0.8, 2: 0.8, 3: 0.8, 4: 0.8, 5: 0.8,   # آسیا
        6: 0.8, 7: 0.5, 8: 0.4, 9: 0.4, 10: 0.4, 11: 0.35,  # لندن
        12: 0.3, 13: 0.3, 14: 0.3, 15: 0.35,               # هم‌پوشانی لندن/NY
        16: 0.4, 17: 0.4, 18: 0.5, 19: 0.6,                # بعدازظهر NY
        20: 0.8, 21: 2.5, 22: 1.5, 23: 1.0,                # رول‌اور
    },
    "slippage_side_pips": 0.1,     # هر طرف ورود/خروج
    "commission_rt_pips": 0.7,     # رفت‌وبرگشت (~$7/لات)
    # جای‌گذار محافظه‌کارانه: هزینه‌ی swap به‌پیپ against پوزیشن در هر
    # رول‌اور 21:00 UTC؛ حساسیت آن در ارزیابی گزارش می‌شود.
    "swap_pips_per_rollover": 0.3,
}

_ONE_PIP = 1e-4
_15MIN = np.timedelta64(15, "m")
_1H = np.timedelta64(1, "h")
_4H = np.timedelta64(4, "h")


# ══════════════════════════════════════════════════════════════════
# داده
# ══════════════════════════════════════════════════════════════════

def load_1m_from_zips(*dirs) -> pd.DataFrame:
    """خواندن مستقیم CSVهای 1m از داخل zipهای HistData (بدون استخراج).

    تایم‌استامپ‌ها همان‌جا به UTC تبدیل می‌شوند (تبدیل یک‌باره‌ی ingest).
    ردیف‌های تکراری (حتی متناقض — روز DST) با keep="first" حذف می‌شوند؛
    طبق قرارداد مخزن.
    """
    frames = []
    for d in dirs:
        for zp in sorted(Path(d).glob("*.zip")):
            with zipfile.ZipFile(zp) as zf:
                for name in zf.namelist():
                    if not name.endswith(".csv"):
                        continue
                    with zf.open(name) as f:
                        raw = pd.read_csv(
                            io.BytesIO(f.read()), sep=";", header=None,
                            names=["timestamp", "open", "high", "low",
                                   "close", "volume"],
                        )
                    raw = raw.set_index(
                        parse_histdata_timestamps(raw["timestamp"]))
                    frames.append(raw[["open", "high", "low", "close"]])
    if not frames:
        raise FileNotFoundError(f"no HistData zips found in: {dirs}")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def resample_ohlc(df_1m: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    out = df_1m.resample(rule, label="left", closed="left").agg(agg)
    return out.dropna(subset=["open", "high", "low", "close"])


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(n).mean()


# ══════════════════════════════════════════════════════════════════
# اجزای استراتژی
# ══════════════════════════════════════════════════════════════════

def find_swings(high: np.ndarray, low: np.ndarray, k: int = 3) -> dict:
    """swing ها با تأیید k-کندل-بعد (بدون هیچ استفاده‌ی آینده قبل از تأیید).

    خروجی: موقعیت/سطح swing ها + confirm_pos = pos + k (کندلی که با
    بسته‌شدنش swing قابل‌استفاده می‌شود).
    """
    h = pd.Series(high)
    l = pd.Series(low)
    prev_hi = h.rolling(k).max().shift(1)     # بیشینه‌ی [i-k .. i-1]
    next_hi = h.rolling(k).max().shift(-k)    # بیشینه‌ی [i+1 .. i+k]
    prev_lo = l.rolling(k).min().shift(1)
    next_lo = l.rolling(k).min().shift(-k)
    hi_mask = (h > prev_hi) & (h > next_hi)
    lo_mask = (l < prev_lo) & (l < next_lo)
    hi_pos = np.flatnonzero(hi_mask.values)
    lo_pos = np.flatnonzero(lo_mask.values)
    return {
        "hi_pos": hi_pos, "hi_level": high[hi_pos], "hi_confirm": hi_pos + k,
        "lo_pos": lo_pos, "lo_level": low[lo_pos], "lo_confirm": lo_pos + k,
    }


def last_confirmed(confirm: np.ndarray, levels: np.ndarray, pos: int,
                   count: int = 1):
    """آخرین `count` swing با confirm_pos ≤ pos (خروجی: لیست سطح‌ها،
    جدیدترین آخر؛ خالی اگر هیچ‌کدام تأیید نشده باشند)."""
    if pos < 0 or len(confirm) == 0:
        return []
    j = int(np.searchsorted(confirm, pos, side="right"))
    start = max(0, j - count)
    return list(levels[start:j])


def trend_from_swings(sw: dict, pos: int) -> int:
    """جهت ساختار ۴ ساعته در موقعیت کندل تکمیل‌شده‌ی `pos`.

    +1: دو swing-high آخر بالاتر و دو swing-low آخر بالاتر؛
    -1: هر دو پایین‌تر؛ 0: غیر از این یا داده‌ی ناکافی.
    """
    hi = last_confirmed(sw["hi_confirm"], sw["hi_level"], pos, 2)
    lo = last_confirmed(sw["lo_confirm"], sw["lo_level"], pos, 2)
    if len(hi) < 2 or len(lo) < 2:
        return 0
    hi_old, hi_new = hi[0], hi[1]
    lo_old, lo_new = lo[0], lo[1]
    if hi_new > hi_old and lo_new > lo_old:
        return 1
    if hi_new < hi_old and lo_new < lo_old:
        return -1
    return 0


def build_zones(df_1h: pd.DataFrame, atr1h: np.ndarray, cfg=CONFIG) -> dict:
    """ماشین حالت نواحی بر اساس کندل‌های ۱ ساعته.

    ناحیه‌ی خرید: عبور close بالای آخرین swing-high تأییدشده؛ ناحیه‌ی
    فروش: عبور close زیر آخرین swing-low تأییدشده. ابطال: close آن‌طرفِ
    سطح به بیش از zone_atr_mult×ATR؛ انقضا: بیش از zone_max_age_bars
    کندل از ایجاد. در حالت فعال فقط شکست swing جدیدتر، ناحیه را به
    روز می‌کند (جلوگیری از ریست‌شدن سن در هر close بالای سطح).
    """
    sw = find_swings(df_1h["high"].values, df_1h["low"].values, cfg["swing_k"])
    close = df_1h["close"].values
    n = len(df_1h)
    mult = cfg["zone_atr_mult"]
    max_age = cfg["zone_max_age_bars"]

    z_long = np.full(n, np.nan)
    z_long_ok = np.zeros(n, dtype=bool)
    z_long_age = np.full(n, -1, dtype=int)
    z_short = np.full(n, np.nan)
    z_short_ok = np.zeros(n, dtype=bool)
    z_short_age = np.full(n, -1, dtype=int)

    hi_ptr = lo_ptr = 0
    last_hi_level = last_hi_pos = None
    last_lo_level = last_lo_pos = None
    # ناحیه‌ی فعال: (level, swing_pos, create_pos)
    long_zone = short_zone = None

    for c in range(n):
        while hi_ptr < len(sw["hi_confirm"]) and sw["hi_confirm"][hi_ptr] <= c:
            last_hi_level, last_hi_pos = sw["hi_level"][hi_ptr], sw["hi_pos"][hi_ptr]
            hi_ptr += 1
        while lo_ptr < len(sw["lo_confirm"]) and sw["lo_confirm"][lo_ptr] <= c:
            last_lo_level, last_lo_pos = sw["lo_level"][lo_ptr], sw["lo_pos"][lo_ptr]
            lo_ptr += 1

        a = atr1h[c]
        if not np.isfinite(a):          # قبل از گرم‌شدن ATR نواحی ساخته نمی‌شوند
            continue

        # ۱) به‌روزرسانی/ابطال نواحی فعال با کندل c
        if long_zone is not None:
            level, sw_pos, create = long_zone
            if c - create > max_age:
                long_zone = None
            elif close[c] < level - mult * a:
                long_zone = None
        if short_zone is not None:
            level, sw_pos, create = short_zone
            if c - create > max_age:
                short_zone = None
            elif close[c] > level + mult * a:
                short_zone = None

        # ۲) شکست جدید؟ (close آن‌طرفِ آخرین swing تأییدشده)
        if last_hi_level is not None and close[c] > last_hi_level:
            if long_zone is None or last_hi_pos > long_zone[1]:
                long_zone = (last_hi_level, last_hi_pos, c)
        if last_lo_level is not None and close[c] < last_lo_level:
            if short_zone is None or last_lo_pos > short_zone[1]:
                short_zone = (last_lo_level, last_lo_pos, c)

        # ۳) ثبت وضعیت در بسته‌شدن کندل c
        if long_zone is not None:
            z_long[c] = long_zone[0]
            z_long_ok[c] = True
            z_long_age[c] = c - long_zone[2]
        if short_zone is not None:
            z_short[c] = short_zone[0]
            z_short_ok[c] = True
            z_short_age[c] = c - short_zone[2]

    return {"long_level": z_long, "long_ok": z_long_ok, "long_age": z_long_age,
            "short_level": z_short, "short_ok": z_short_ok, "short_age": z_short_age}


def trigger_flags(o: np.ndarray, h: np.ndarray, l: np.ndarray,
                  c: np.ndarray, cfg=CONFIG) -> dict:
    """الگوهای ماشه‌ی ۱۵ دقیقه‌ای (برداری؛ فقط کندل‌های تکمیل‌شده)."""
    o, h, l, c = (np.asarray(x, dtype=float) for x in (o, h, l, c))
    rng = h - l
    safe = rng > 0
    body = np.abs(c - o)
    body_ratio = np.where(safe, body / np.where(safe, rng, 1.0), 1.0)
    lower = np.where(safe, (np.minimum(o, c) - l) / np.where(safe, rng, 1.0), 0.0)
    upper = np.where(safe, (h - np.maximum(o, c)) / np.where(safe, rng, 1.0), 0.0)

    lb = cfg["pin_lookback"]
    lo20 = pd.Series(l).rolling(lb).min().shift(1).values   # کف [i-lb .. i-1]
    hi20 = pd.Series(h).rolling(lb).max().shift(1).values

    pin_bull = (lower >= cfg["pin_shadow_frac"]) & (body_ratio <= cfg["pin_body_frac"]) \
        & (l < lo20)
    pin_bear = (upper >= cfg["pin_shadow_frac"]) & (body_ratio <= cfg["pin_body_frac"]) \
        & (h > hi20)
    # کندل‌های اول (lookback ناقص) → False
    pin_bull &= np.isfinite(lo20)
    pin_bear &= np.isfinite(hi20)

    prev_bear = np.zeros(len(c), dtype=bool)
    prev_bull = np.zeros(len(c), dtype=bool)
    curr_bull = np.zeros(len(c), dtype=bool)
    curr_bear = np.zeros(len(c), dtype=bool)
    eng_bull = np.zeros(len(c), dtype=bool)
    eng_bear = np.zeros(len(c), dtype=bool)
    if len(c) > 1:
        prev_bear[1:] = c[:-1] < o[:-1]
        prev_bull[1:] = c[:-1] > o[:-1]
        curr_bull[1:] = c[1:] > o[1:]
        curr_bear[1:] = c[1:] < o[1:]
        # بدنه‌ی فعلی به‌طور اکید کل بدنه‌ی قبلی را می‌پوشاند
        eng_bull[1:] = curr_bull[1:] & prev_bear[1:] \
            & (o[1:] < c[:-1]) & (c[1:] > o[:-1])
        eng_bear[1:] = curr_bear[1:] & prev_bull[1:] \
            & (o[1:] > c[:-1]) & (c[1:] < o[:-1])

    return {
        "pin_bull": pin_bull, "pin_bear": pin_bear,
        "eng_bull": eng_bull, "eng_bear": eng_bear,
    }


# ══════════════════════════════════════════════════════════════════
# مونتاژ سیگنال‌ها
# ══════════════════════════════════════════════════════════════════

def build_components(df_1m: pd.DataFrame, cfg=CONFIG) -> dict:
    """همه‌ی سری‌های لازم برای سیگنال‌سازی/بک‌تست (بدون هیچ نگاه به آینده)."""
    df15 = resample_ohlc(df_1m, "15min")
    df1h = resample_ohlc(df_1m, "1h")
    df4h = resample_ohlc(df_1m, "4h")

    atr15 = atr(df15, cfg["atr_len"]).values
    atr1h = atr(df1h, cfg["atr_len"]).values
    sw15 = find_swings(df15["high"].values, df15["low"].values, cfg["swing_k"])
    sw4h = find_swings(df4h["high"].values, df4h["low"].values, cfg["swing_k"])
    zones = build_zones(df1h, atr1h, cfg)
    trig = trigger_flags(df15["open"].values, df15["high"].values,
                         df15["low"].values, df15["close"].values, cfg)

    starts15 = df15.index.values
    starts1h = df1h.index.values
    starts4h = df4h.index.values
    # گپ‌بسته‌شدن اجباری: کندلی که کندلِ بعدی‌اش ≥ gap_close_hours دیرتر شروع می‌شود
    n15 = len(df15)
    force_close = np.zeros(n15, dtype=bool)
    if n15 > 1:
        gap = starts15[1:] - (starts15[:-1] + _15MIN)
        force_close[:-1] = gap >= np.timedelta64(int(cfg["gap_close_hours"] * 60), "m")

    return {
        "cfg": cfg,
        "n15": n15,
        "starts15": starts15,
        "o15": df15["open"].values, "h15": df15["high"].values,
        "l15": df15["low"].values, "c15": df15["close"].values,
        "atr15": atr15, "sw15": sw15, "trig": trig,
        "starts1h": starts1h, "atr1h": atr1h, "zones": zones,
        "atr4h": atr(df4h, cfg["atr_len"]).values,
        "starts4h": starts4h, "sw4h": sw4h,
        "starts1m": df_1m.index.values,
        "h1m": df_1m["high"].values, "l1m": df_1m["low"].values,
        "force_close15": force_close,
    }


def build_components_from_15m(df15: pd.DataFrame, cfg=CONFIG) -> dict:
    """اجزا از فریم 15m موجود (مسیر زنده) — هم‌ارز build_components.

    در پژوهش، 15m از 1m ساخته می‌شود؛ در سرو زنده yfinance خودش 15m
    می‌دهد. 1h و 4h از همان 15m بازنمونه می‌شوند (همان قواعد
    label/closed=left) ⇒ معنای یکسان با مسیر پژوهش.
    """
    df1h = resample_ohlc(df15, "1h")
    df4h = resample_ohlc(df15, "4h")

    atr15 = atr(df15, cfg["atr_len"]).values
    atr1h = atr(df1h, cfg["atr_len"]).values
    sw15 = find_swings(df15["high"].values, df15["low"].values, cfg["swing_k"])
    sw4h = find_swings(df4h["high"].values, df4h["low"].values, cfg["swing_k"])
    zones = build_zones(df1h, atr1h, cfg)
    trig = trigger_flags(df15["open"].values, df15["high"].values,
                         df15["low"].values, df15["close"].values, cfg)

    starts15 = df15.index.values
    n15 = len(df15)
    force_close = np.zeros(n15, dtype=bool)
    if n15 > 1:
        gap = starts15[1:] - (starts15[:-1] + _15MIN)
        force_close[:-1] = gap >= np.timedelta64(int(cfg["gap_close_hours"] * 60), "m")

    return {
        "cfg": cfg,
        "n15": n15,
        "starts15": starts15,
        "o15": df15["open"].values, "h15": df15["high"].values,
        "l15": df15["low"].values, "c15": df15["close"].values,
        "atr15": atr15, "sw15": sw15, "trig": trig,
        "starts1h": df1h.index.values, "atr1h": atr1h, "zones": zones,
        "starts4h": df4h.index.values, "sw4h": sw4h,
        "atr4h": atr(df4h, cfg["atr_len"]).values,
        "starts1m": None,      # در مسیر زنده 1m نداریم؛ حل ابهام کندل‌ها
        "h1m": None, "l1m": None,   # با اولویت SL انجام می‌شود (محافظه‌کارانه)
        "force_close15": force_close,
    }


def _completed_pos(starts: np.ndarray, bar: np.timedelta64,
                   decision_time) -> int:
    """موقعیت آخرین کندلی که تا `decision_time` بسته شده (یا -1)."""
    t = np.datetime64(decision_time)
    j = int(np.searchsorted(starts, t - bar, side="right")) - 1
    return j


def _signal_row(i: int, direction: int, comp: dict) -> dict | None:
    """ساخت یک ردیف سیگنال برای کندل 15m موضع i با جهت مشخص.

    فقط از داده‌های بسته‌شده تا لحظه‌ی تصمیم (بسته‌شدن کندل i) استفاده
    می‌کند — خالص؛ برای تست بازگشتی (invariance) طراحی شده است.
    """
    cfg = comp["cfg"]
    if i < cfg["pin_lookback"] + 1 or i + 1 >= comp["n15"]:
        return None
    a15 = comp["atr15"][i]
    if not np.isfinite(a15):
        return None

    decision_time = comp["starts15"][i] + _15MIN
    pos1 = _completed_pos(comp["starts1h"], _1H, decision_time)
    pos4 = _completed_pos(comp["starts4h"], _4H, decision_time)

    trend = trend_from_swings(comp["sw4h"], pos4) if pos4 >= 0 else 0

    zone_ok = False
    zone_level = np.nan
    zone_active = False
    zone_dist_atr = np.nan
    zone_age = -1
    if pos1 >= 0:
        z = comp["zones"]
        a1h = comp["atr1h"][pos1]
        if np.isfinite(a1h):
            if direction == 1 and z["long_ok"][pos1]:
                zone_active = True
                zone_level = z["long_level"][pos1]
                zone_age = int(z["long_age"][pos1])
                zone_dist_atr = abs(comp["c15"][i] - zone_level) / a1h
                zone_ok = zone_dist_atr <= cfg["zone_atr_mult"]
            elif direction == -1 and z["short_ok"][pos1]:
                zone_active = True
                zone_level = z["short_level"][pos1]
                zone_age = int(z["short_age"][pos1])
                zone_dist_atr = abs(comp["c15"][i] - zone_level) / a1h
                zone_ok = zone_dist_atr <= cfg["zone_atr_mult"]

    # SL: پشت کندل ماشه و آخرین swing تأییدشده‌ی 15m ± 0.1×ATR15
    sw = comp["sw15"]
    no_swing = False
    if direction == 1:
        lows = last_confirmed(sw["lo_confirm"], sw["lo_level"], i, 1)
        base = min(comp["l15"][i], lows[0]) if lows else comp["l15"][i]
        no_swing = not lows
        sl_level = base - cfg["sl_atr_buffer"] * a15
    else:
        highs = last_confirmed(sw["hi_confirm"], sw["hi_level"], i, 1)
        base = max(comp["h15"][i], highs[0]) if highs else comp["h15"][i]
        no_swing = not highs
        sl_level = base + cfg["sl_atr_buffer"] * a15

    return {
        "t_idx": i,
        "time": comp["starts15"][i],
        "entry_idx": i + 1,
        "direction": direction,
        "close": float(comp["c15"][i]),
        "sl_level": float(sl_level),
        "atr15": float(a15),
        "trend": int(trend),
        "dir_ok": trend == direction,
        "zone_ok": bool(zone_ok),
        "zone_level": float(zone_level) if np.isfinite(zone_level) else None,
        "zone_active": bool(zone_active),
        "zone_dist_atr": float(zone_dist_atr) if np.isfinite(zone_dist_atr) else None,
        "zone_age": int(zone_age),
        "no_swing": no_swing,
    }


def generate_signals(df_1m: pd.DataFrame, cfg=CONFIG):
    """همه‌ی سیگنال‌های ماشه (بدون فیلتر لایه‌ها) + اجزا.

    هر کندل حداکثر یک سیگنال می‌دهد؛ ماشه‌ی متناقض (الگوی صعودی و
    نزولی هم‌زمان) رد می‌شود. فیلترهای لایه ۳/۴ به‌صورت پرچم در ردیف
    هستند و ارزیابی جداگانه رویشان انجام می‌شود.
    """
    comp = build_components(df_1m, cfg)
    trig = comp["trig"]
    bull = trig["pin_bull"] | trig["eng_bull"]
    bear = trig["pin_bear"] | trig["eng_bear"]
    ok_bull = bull & ~bear
    ok_bear = bear & ~bull

    rows = []
    for i in np.flatnonzero(ok_bull):
        r = _signal_row(int(i), 1, comp)
        if r is not None:
            r["is_pin"] = bool(trig["pin_bull"][i])
            r["is_engulf"] = bool(trig["eng_bull"][i])
            rows.append(r)
    for i in np.flatnonzero(ok_bear):
        r = _signal_row(int(i), -1, comp)
        if r is not None:
            r["is_pin"] = bool(trig["pin_bear"][i])
            r["is_engulf"] = bool(trig["eng_bear"][i])
            rows.append(r)

    signals = pd.DataFrame(rows)
    if len(signals):
        signals = signals.sort_values("time").reset_index(drop=True)
    return signals, comp


def make_random_signals(comp: dict, n: int, seed: int, cfg=CONFIG) -> pd.DataFrame:
    """پایه‌ی لایه ۱: ورودهای تصادفی با همان ماشین SL/TP.

    n کندل 15m به‌طور یکنواخت از کندل‌های معتبر نمونه‌گیری می‌شود؛ جهت
    ±۱ با احتمال مساوی (RNG با seed). بقیه‌ی ماشین‌الحساب عین سیگنال
    واقعی است (همان _signal_row) — فقط «انتخاب لحظه و جهت» تصادفی است.
    """
    rng = np.random.default_rng(seed)
    trig = comp["trig"]
    conflict = (trig["pin_bull"] | trig["eng_bull"]) & (trig["pin_bear"] | trig["eng_bear"])
    valid = np.flatnonzero(~conflict)
    valid = valid[(valid >= cfg["pin_lookback"] + 1) & (valid < comp["n15"] - 1)]
    valid = valid[np.isfinite(comp["atr15"][valid])]
    if len(valid) == 0:
        return pd.DataFrame()

    idx = rng.choice(valid, size=min(n, len(valid)), replace=False)
    directions = rng.choice([-1, 1], size=len(idx))
    rows = []
    for i, d in zip(idx, directions):
        r = _signal_row(int(i), int(d), comp)
        if r is not None:
            r["is_pin"] = False
            r["is_engulf"] = False
            rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("time").reset_index(drop=True)
    return out


# ══════════════════════════════════════════════════════════════════
# بک‌تست
# ══════════════════════════════════════════════════════════════════

def count_rollovers(t0, t1) -> int:
    """تعداد رول‌اورهای 21:00 UTC در بازه‌ی (t0, t1]."""
    t0 = pd.Timestamp(t0)
    t1 = pd.Timestamp(t1)
    first = t0.normalize() + pd.Timedelta(hours=21)
    if first <= t0:
        first += pd.Timedelta(days=1)
    if first > t1:
        return 0
    return 1 + int((t1 - first) // pd.Timedelta(days=1))


def cost_pips_rt(entry_hour: int, n_rollovers: int, cfg=CONFIG) -> float:
    """هزینه‌ی رفت‌وبرگشت به پیپ: spread(ساعت ورود) + اسلیپیج دو طرف
    + کمیسون + swap رول‌اورها."""
    return (cfg["spread_by_hour"][entry_hour]
            + 2 * cfg["slippage_side_pips"]
            + cfg["commission_rt_pips"]
            + cfg["swap_pips_per_rollover"] * n_rollovers)


def _resolve_both_1m(comp: dict, j15: int, long: bool, entry: float,
                     sl: float, tp: float, cfg=CONFIG):
    """حل کندل هم-TP-هم-SL با داده‌ی ۱ دقیقه؛ حل‌نشده → SL (طبق مشخصات).

    در مسیر زنده 1m در دسترس نیست (starts1m=None) ⇒ بلافاصله SL
    حساب می‌شود — همان قرارداد محافظه‌کارانه‌ی «حل‌نشده».
    """
    if comp.get("starts1m") is None:
        return sl, comp["starts15"][j15] + _15MIN, "sl_unresolved"
    s = comp["starts15"][j15]
    lo = int(np.searchsorted(comp["starts1m"], s, side="left"))
    hi = int(np.searchsorted(comp["starts1m"], s + _15MIN, side="left"))
    for m in range(lo, hi):
        hit_sl = comp["l1m"][m] <= sl if long else comp["h1m"][m] >= sl
        hit_tp = comp["h1m"][m] >= tp if long else comp["l1m"][m] <= tp
        if hit_sl:                      # اولویت SL در ابهام (محافظه‌کارانه)
            return sl, comp["starts1m"][m], "sl_1m"
        if hit_tp:
            return tp, comp["starts1m"][m], "tp_1m"
    return sl, s + _15MIN, "sl_unresolved"   # داده‌ی 1m ناکافی → SL


def simulate_trade(sig, comp: dict) -> dict:
    """شبیه‌سازی خروجِ یک معامله‌ی مجزا — بدون قاعده‌ی تک‌پوزیشن.

    همان ماشین backtest_trades (ورود open کندل بعدی؛ TP/SL/تایم‌اوت/گپ؛
    حل ۱ دقیقه‌ای؛ هزینه‌ی ساعتی + swap). برای برچسب‌زنی ML هر سیگنال
    مستقل شبیه‌سازی می‌شود؛ قاعده‌ی ترتیبی فقط در backtest_trades اعمال
    می‌شود.
    """
    cfg = comp["cfg"]
    S = comp["starts15"]
    O, H, L, C = comp["o15"], comp["h15"], comp["l15"], comp["c15"]
    n15 = comp["n15"]
    hold_ns = np.timedelta64(int(cfg["max_hold_hours"] * 60), "m")

    entry_idx = int(sig.entry_idx)
    entry_time = S[entry_idx]
    long_ = sig.direction == 1
    entry = float(O[entry_idx])
    sl = float(sig.sl_level)
    d = (entry - sl) if long_ else (sl - entry)

    exit_price = exit_time = reason = None
    if d <= 0:
        # گپِ ورود از سطح SL: معامله در همان لحظه بسته می‌شود (خرجِ هزینه)
        exit_price, exit_time = entry, entry_time
        reason = "entry_gap_stop"
        dd = abs(sig.close - sl) or _ONE_PIP
    else:
        dd = d
        tp = entry + cfg["tp_rr"] * d if long_ else entry - cfg["tp_rr"] * d
        limit = entry_time + hold_ns
        j = entry_idx
        while j < n15 and S[j] < limit:
            if long_:
                if O[j] <= sl:
                    exit_price, exit_time, reason = O[j], S[j], "gap_exit"
                    break
                both = (H[j] >= tp) and (L[j] <= sl)
                if both:
                    exit_price, t, reason = _resolve_both_1m(
                        comp, j, True, entry, sl, tp, cfg)
                    exit_time = t
                    break
                if L[j] <= sl:
                    exit_price, exit_time, reason = sl, S[j] + _15MIN, "sl"
                    break
                if H[j] >= tp:
                    exit_price, exit_time, reason = tp, S[j] + _15MIN, "tp"
                    break
            else:
                if O[j] >= sl:
                    exit_price, exit_time, reason = O[j], S[j], "gap_exit"
                    break
                both = (L[j] <= tp) and (H[j] >= sl)
                if both:
                    exit_price, t, reason = _resolve_both_1m(
                        comp, j, False, entry, sl, tp, cfg)
                    exit_time = t
                    break
                if H[j] >= sl:
                    exit_price, exit_time, reason = sl, S[j] + _15MIN, "sl"
                    break
                if L[j] <= tp:
                    exit_price, exit_time, reason = tp, S[j] + _15MIN, "tp"
                    break
            if comp["force_close15"][j]:
                exit_price, exit_time, reason = C[j], S[j] + _15MIN, "gap_close"
                break
            j += 1
        if exit_price is None:
            j_last = min(j, n15) - 1
            if j_last < entry_idx:
                j_last = entry_idx
            exit_price, exit_time, reason = C[j_last], S[j_last] + _15MIN, "timeout"

    n_roll = count_rollovers(entry_time, exit_time)
    cost = cost_pips_rt(int(pd.Timestamp(entry_time).hour), n_roll, cfg)
    gross = (exit_price - entry) if long_ else (entry - exit_price)
    if sig.is_pin and sig.is_engulf:
        pattern = "pin+engulf"
    elif sig.is_pin:
        pattern = "pin"
    elif sig.is_engulf:
        pattern = "engulf"
    else:
        pattern = "random"   # پایه‌ی تصادفی لایه ۱
    return {
        "entry_time": pd.Timestamp(entry_time),
        "exit_time": pd.Timestamp(exit_time),
        "direction": int(sig.direction),
        "pattern": pattern,
        "exit_reason": reason,
        "entry": entry,
        "exit": float(exit_price),
        "d": float(dd),
        "n_rollovers": int(n_roll),
        "cost_pips": float(cost),
        "gross_R": float(gross / dd),
        "net_R": float((gross - cost * _ONE_PIP) / dd),
        "exit_date": pd.Timestamp(exit_time).date(),
    }


def backtest_trades(signals: pd.DataFrame, comp: dict) -> pd.DataFrame:
    """بک‌تست ترتیبی (یک پوزیشن باز؛ skip در تساوی، طبق قرارداد مخزن).

    ورود: open کندل بعدی. خروج: TP/SL/تایم‌اوت/گپ (simulate_trade).
    خروجی: واحد R (سود-و-زیان خالص تقسیم بر فاصله‌ی ریسک واقعی ورود تا SL).
    """
    cols = ["entry_time", "exit_time", "direction", "pattern", "exit_reason",
            "entry", "exit", "d", "n_rollovers", "cost_pips",
            "gross_R", "net_R", "exit_date"]
    if len(signals) == 0:
        return pd.DataFrame(columns=cols)

    trades = []
    occupied_until = None
    for sig in signals.itertuples():
        entry_time = comp["starts15"][int(sig.entry_idx)]
        if occupied_until is not None and entry_time <= occupied_until:
            continue
        row = simulate_trade(sig, comp)
        trades.append(row)
        # معاملات پذیرفته‌شده هم‌پوشان نیستند ⇒ خروج‌ها صعودی‌اند
        occupied_until = row["exit_time"]

    return pd.DataFrame(trades, columns=cols)


def net_R_at_flat_bps(trades: pd.DataFrame, bps: float) -> pd.Series:
    """خالص R با هزینه‌ی مسطح (برای حساسیت 1–3 bps) روی همان لیست معاملات."""
    cost_R = bps * 1e-4 * trades["entry"] / trades["d"]
    return trades["gross_R"] - cost_R
