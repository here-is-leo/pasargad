"""ارزیابی آزمایش §۸-۱: سه استراتژی پایه + PA، هم‌بستگی و ترکیب.

پروتکل (p4a-protocol در experiments.csv — قبل از هر اجرا ثابت شده):
- فقط dev = 2000-2023 (دو نیمه 2000-2011 و 2012-2023). دوره‌ی 2024-2026
  قبلاً با یک ارزیابیِ ثبت‌شده مصرف شده (p3-final-oneshot) ⇒ این آزمایش
  به‌هیچ‌وجه نمی‌تواند مزیت «تأییدشده» ادعا کند؛ آزمون نهایی معتبر،
  paper trading است.
- هر استراتژی تکی با ماشین مشترک (ورود open بعدی؛ SL=1×ATR15؛ TP=2R؛
  12h؛ تک‌پوزیشن؛ هزینه‌ی کامل) و همان کتاب ترتیبی ارزیابی می‌شود.
- ترکیب: ادغام زمانی چهار جریان (تساوی: PA→trend→london→meanrev) با
  تک‌پوزیشن در کل پورتفوی.
- هم‌بستگی: میانگین روزانه‌ی net_R هر جریان (روز بدون معامله = 0؛
  outer join)، Pearson و Spearman.
- معیارها (پیش‌ثبت): «امیدبخش برای paper trading» = PF>1 و meanR>0 در
  هر دو نیمه؛ ترکیب فقط اگر در هر دو نیمه PF و meanR را از بهترین
  تکی بهبود دهد. هیچ تنظیم پارامتر؛ یک اجرا؛ همه‌ی نتایج ثبت می‌شوند.

اجرا:
    python src/baseline_eval.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import profit_factor
from baseline_strategies import (combine_books, daily_frame,
                                 london_break_signals,
                                 mean_reversion_signals,
                                 trend_daily_signals)
from price_action import (CONFIG, backtest_trades, generate_signals,
                          load_1m_from_zips, net_R_at_flat_bps)
from price_action_eval import sensitivity_table  # گزارش حساسیت مشترک

RAW_OLD = Path("data/raw_hist_old")
PROCESSED = Path("data/processed")

HALVES = [("2000-01-01", "2012-01-01"), ("2012-01-01", "2024-01-01")]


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
    out = []
    for (hs, he) in HALVES:
        sub = trades[(t >= pd.Timestamp(hs)) & (t < pd.Timestamp(he))]
        out.append(_metrics(sub))
    return out


def _daily_net_r(trades) -> pd.Series:
    s = trades.groupby("exit_date")["net_R"].sum()
    s.index = pd.to_datetime(list(s.index))
    return s.sort_index()


def main():
    print("بارگذاری 1m سال‌های 2000-2023 ...")
    df1m = load_1m_from_zips(RAW_OLD)
    print(f"ردیف 1m: {len(df1m):,}  ({df1m.index.min()} -> {df1m.index.max()})")

    pa_signals, comp = generate_signals(df1m, CONFIG)
    daily = daily_frame(df1m)
    streams = {
        "pa_l2": pa_signals,
        "trend_daily": trend_daily_signals(comp, daily),
        "london_break": london_break_signals(comp),
        "mean_reversion": mean_reversion_signals(comp),
    }

    trades_by = {}
    print(f"\n{'=' * 76}\nکتاب‌های تکی (ترتیبی، تک‌پوزیشن)\n{'=' * 76}")
    for name, sigs in streams.items():
        trades = backtest_trades(sigs, comp)
        trades_by[name] = trades
        m = _metrics(trades)
        h1, h2 = _halves_metrics(trades)
        print(f"{name:<14} {_fmt(m)}   | نیمه‌ها: "
              f"[{h1['n']:>5}/{h1['pf']:.3f}/{h1['meanR']:+.4f}] "
              f"[{h2['n']:>5}/{h2['pf']:.3f}/{h2['meanR']:+.4f}]")

    print(f"\n{'=' * 76}\nترکیب (ادغام زمانی چهار جریان؛ تک‌پوزیشن)\n{'=' * 76}")
    combined = backtest_trades(combine_books(streams), comp)
    cm = _metrics(combined)
    ch1, ch2 = _halves_metrics(combined)
    print(f"{'combined':<14} {_fmt(cm)}   | نیمه‌ها: "
          f"[{ch1['n']:>5}/{ch1['pf']:.3f}/{ch1['meanR']:+.4f}] "
          f"[{ch2['n']:>5}/{ch2['pf']:.3f}/{ch2['meanR']:+.4f}]")

    best_single = max(
        trades_by, key=lambda k: _metrics(trades_by[k])["meanR"])
    bm = _metrics(trades_by[best_single])
    print(f"\nبهترین تکی (meanR): {best_single} — {_fmt(bm)}")
    improve = (not np.isnan(cm["pf"]) and not np.isnan(bm["pf"])
               and cm["pf"] > bm["pf"] and cm["meanR"] > bm["meanR"])
    print(f"ترکیب از بهترین تکی بهتر است (PF و meanR): "
          f"{'بله' if improve else 'خیر'}")

    print(f"\n{'=' * 76}\nهم‌بستگی سود روزانه‌ی خالص (روز بدون معامله=0)\n{'=' * 76}")
    dailies = pd.DataFrame(
        {name: _daily_net_r(t) for name, t in trades_by.items() if len(t)}
    ).fillna(0.0)
    pearson = dailies.corr(method="pearson")
    spearman = dailies.corr(method="spearman")
    print("Pearson:")
    print(pearson.round(3).to_string())
    print("Spearman:")
    print(spearman.round(3).to_string())

    print(f"\nحساسیت هزینه (مسافت ثابت معاملات) — ترکیب:")
    sensitivity_table(combined, "combined")

    # تفکیک سهم استراتژی‌ها در کتاب ترکیبی (توسط الگو/برچسب گزارش نمی‌شود
    # چون pattern برای پایه‌ها «random» است؛ سهم را از خود سیگنال‌ها می‌آوریم)
    merged = combine_books(streams)
    print(f"\nسیگنال‌ها: " + ", ".join(
        f"{k}={len(v):,}" for k, v in streams.items()))
    print(f"معاملات ترکیبی: {len(combined):,} "
          f"(از {len(merged):,} سیگنال ادغام‌شده؛ بقیه به‌دلیل تک‌پوزیشن رد شدند)")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, t in trades_by.items():
        t.to_parquet(PROCESSED / f"p4a_{name}_trades.parquet")
    combined.to_parquet(PROCESSED / "p4a_combined_trades.parquet")
    print(f"\nذخیره: p4a_*_trades.parquet در {PROCESSED}")


if __name__ == "__main__":
    main()
