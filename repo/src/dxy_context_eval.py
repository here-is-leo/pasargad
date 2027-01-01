"""آزمایش اختیاری §۸-۲ — زمینه‌ی DXY برای سیگنال‌های Price Action.

پروتکل (p4b-protocol در experiments.csv — قبل از هر اجرا ثابت شده):
- داده: DXY روزانه از yfinance (DX-Y.NYB)؛ برای هر سیگنال، «بازده‌ی
  لگاریتمی آخرین کندل روزانه‌ی DXY که پیش از روز تقویمیِ لحظه‌ی تصمیم
  بسته شده» (قید پرامپت: فقط مقدار منتشرشده در لحظه‌ی تصمیم — این
  قاعده محافظه‌کارانه و بدون‌نشت است: کندل هم‌روزِ در حال تشکیل هرگز
  استفاده نمی‌شود).
- تقسیم‌بندی پیش‌ثبت‌شده (فقط همین دو): cond = sign(dxy_ret) × جهت
  سیگنال؛ +۱ = حرکت DXY از روز قبل «موافق» معامله (DXY پایین برای لانگ
  EURUSD)؛ −۱ = مخالف. صفر (DXY بدون تغییر): جدا گزارش می‌شود ولی
  معیار نیست.
- معیار موفقیت (پیش‌ثبت): پارتیشن تنها در صورتی «کاندیدای paper
  trading» است که PF>1 و meanR>0 در «هر دو نیمه‌ی dev» با n≥300 در هر
  نیمه، و بهتر از پایه‌ی همه‌ی سیگنال‌ها در هر دو نیمه باشد.
- گزارش سلامت: هم‌بستگی بازده روزانه‌ی DXY و EURUSD (انتظار: منفی قوی).
- دامنه: فقط dev (۲۰۰۰–۲۰۲۳)؛ دوره‌ی ۲۰۲۴–۲۶ مصرف‌شده است و این آزمایش
  نمی‌تواند مزیت تأییدشده ادعا کند. یک اجرا؛ بدون هیچ تنظیم.

اجرا:
    python src/dxy_context_eval.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import profit_factor
from price_action import (CONFIG, backtest_trades, generate_signals,
                          load_1m_from_zips, net_R_at_flat_bps)
from price_action_eval import sensitivity_table

RAW_OLD = Path("data/raw_hist_old")
DXY_CACHE = Path("data/raw/dxy_daily.parquet")
PROCESSED = Path("data/processed")

HALVES = [("2000-01-01", "2012-01-01"), ("2012-01-01", "2024-01-01")]
MIN_HALF_N = 300


def fetch_dxy_daily() -> pd.DataFrame:
    """DXY روزانه با کش محلی (برای بازتولید، دانلود یک‌بار ذخیره می‌شود)."""
    if DXY_CACHE.exists():
        df = pd.read_parquet(DXY_CACHE)
        print(f"DXY (کش): {len(df):,} کندل  ({df.index.min().date()} -> "
              f"{df.index.max().date()})")
        return df
    import yfinance as yf
    raw = yf.download("DX-Y.NYB", interval="1d", start="1999-12-01",
                      end="2024-01-15", progress=False, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    DXY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DXY_CACHE)
    print(f"DXY (دانلود و کش): {len(df):,} کندل "
          f"({df.index.min().date()} -> {df.index.max().date()})")
    return df


def attach_dxy_context(signals: pd.DataFrame, dxy: pd.DataFrame):
    """افزودن dxy_ret (بازده‌ی آخرین کندلِ بسته‌شده‌ی قبل از روز تصمیم).

    قاعده‌ی بدون‌نشت: برای تصمیم در روز تقویمی D، آخرین کندل مجاز کاندی
    است با تاریخ < D. کندل روز D (که ~۲۲:۰۰ UTC بسته می‌شود) هرگز
    استفاده نمی‌شود — حتی اواخر روز؛ محافظه‌کارانه و idempotent.
    """
    rets = np.log(dxy["Close"]).diff()
    dates = dxy.index
    sig_dates = pd.to_datetime(signals["time"]).dt.tz_localize(None).dt.normalize()
    # برای هر روز تصمیم، ایندکس آخرین کندل DXY با تاریخ < روز
    pos = np.searchsorted(dates.values, sig_dates.values, side="left") - 1
    out = signals.copy()
    out["dxy_bar_date"] = [dates[p] if p >= 0 else pd.NaT for p in pos]
    out["dxy_ret"] = [rets.iloc[p] if p >= 1 else np.nan for p in pos]
    return out


def _metrics(trades):
    if len(trades) == 0:
        return {"n": 0, "pf": np.nan, "win": np.nan, "meanR": np.nan}
    net = trades["net_R"]
    return {"n": len(trades), "pf": profit_factor(net),
            "win": float((net > 0).mean()), "meanR": float(net.mean())}


def _fmt(m):
    if m["n"] == 0:
        return "n=0"
    return (f"n={m['n']:>5}  PF={m['pf']:>6.3f}  win={m['win']:.3f}  "
            f"meanR={m['meanR']:+.4f}")


def _halves_metrics(trades):
    t = pd.to_datetime(trades["entry_time"])
    return [_metrics(trades[(t >= pd.Timestamp(hs)) & (t < pd.Timestamp(he))])
            for (hs, he) in HALVES]


def _signals_view(sigs):
    out = sigs.rename(columns={"is_pin_raw": "is_pin",
                               "is_engulf_raw": "is_engulf"})
    return out.sort_values("time").reset_index(drop=True)


def main():
    print("بارگذاری 1m سال‌های 2000-2023 ...")
    df1m = load_1m_from_zips(RAW_OLD)
    signals, comp = generate_signals(df1m, CONFIG)
    print(f"سیگنال‌های PA: {len(signals):,}")

    dxy = fetch_dxy_daily()
    sig = attach_dxy_context(signals, dxy)
    have = sig["dxy_ret"].notna()
    print(f"سیگنال‌های دارای زمینه‌ی DXY: {have.sum():,} "
          f"({have.mean():.1%}؛ بدون: {(~have).sum():,})")

    # ── گزارش سلامت: هم‌بستگی بازده روزانه DXY/EURUSD ──
    eur_d = df1m["close"].resample("1D").last().dropna()
    if getattr(eur_d.index, "tz", None) is not None:
        eur_d.index = eur_d.index.tz_convert("UTC").tz_localize(None)
    eur_ret = np.log(eur_d).diff()
    dxy_ret_daily = np.log(dxy["Close"]).diff()
    j = pd.concat([eur_ret, dxy_ret_daily], axis=1, keys=["eur", "dxy"]).dropna()
    print(f"\nهم‌بستگی بازده روزانه EURUSD–DXY (n={len(j):,}): "
          f"Pearson={j['eur'].corr(j['dxy']):+.3f}  "
          f"Spearman={j['eur'].corr(j['dxy'], method='spearman'):+.3f}")

    # ── پایه ──
    base_trades = backtest_trades(signals, comp)
    bm = _metrics(base_trades)
    bh1, bh2 = _halves_metrics(base_trades)
    print(f"\nپایه (همه‌ی سیگنال‌ها): {_fmt(bm)} | نیمه‌ها: "
          f"[{bh1['n']}/{bh1['pf']:.3f}/{bh1['meanR']:+.4f}] "
          f"[{bh2['n']}/{bh2['pf']:.3f}/{bh2['meanR']:+.4f}]")

    # ── دو پارتیشن پیش‌ثبت‌شده ──
    cond = np.sign(sig["dxy_ret"]) * sig["direction"]
    verdicts = {}
    for name, mask in [
        ("DXY-موافق (cond=+1)", (cond == 1)),
        ("DXY-مخالف (cond=-1)", (cond == -1)),
        ("DXY-خنثی  (cond=0)", (cond == 0)),
    ]:
        part = sig[mask.values].reset_index(drop=True)
        trades = backtest_trades(part, comp)
        m = _metrics(trades)
        h1, h2 = _halves_metrics(trades)
        print(f"\n{name:<22} {_fmt(m)} | نیمه‌ها: "
              f"[{h1['n']:>5}/{h1['pf']:.3f}/{h1['meanR']:+.4f}] "
              f"[{h2['n']:>5}/{h2['pf']:.3f}/{h2['meanR']:+.4f}]")
        ok = (m["n"] > 0
              and h1["n"] >= MIN_HALF_N and h2["n"] >= MIN_HALF_N
              and h1["pf"] > 1 and h2["pf"] > 1
              and h1["meanR"] > 0 and h2["meanR"] > 0
              and h1["pf"] > bh1["pf"] and h2["pf"] > bh2["pf"]
              and h1["meanR"] > bh1["meanR"] and h2["meanR"] > bh2["meanR"])
        verdicts[name] = ok
        print(f"{'  >>> کاندیدای paper trading: بله' if ok else '  >>> کاندیدای paper trading: خیر'}")
        if len(trades) and mask.sum() >= 1000:
            sensitivity_table(trades, name)

    print(f"\n>>> جمع‌بندی §۸-۲ (پیش‌ثبت): "
          f"{'هیچ پارتیشنی کاندیدا نیست' if not any(verdicts.values()) else 'کاندیدا: ' + str([k for k,v in verdicts.items() if v])}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    sig.to_parquet(PROCESSED / "p4b_signals_dxy.parquet")
    print(f"\nذخیره: {PROCESSED / 'p4b_signals_dxy.parquet'}")


if __name__ == "__main__":
    main()
