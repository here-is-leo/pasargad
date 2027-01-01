"""ارزیابی لایه‌های استراتژی Price Action (مرحله ۲) — فقط با قواعد پیش‌ثبت‌شده.

پروتکل (p2-protocol در experiments.csv — قبل از هر اجرا ثابت شده):
- dev = 2000-05-30..2023-12-29 (دو نیمه: 2000-2011 و 2012-2023)؛
  تست نهایی یک‌باره = 2024-01-01..2026-11-13 (مصرف‌شده تلقی می‌شود؛
  آزمون واقعی paper trading است).
- بدون هیچ تنظیم پارامتر؛ تنها انتخاب، «نگه‌داشتن/حذف فیلترها» است.
- قاعده‌ی بقا: لایه در «هر دو نیمه‌ی dev» PF_خالص > 1 و میانگین R > 0 داشته
  باشد؛ فیلتر (جهت 4h / ناحیه) فقط وقتی نگه داشته می‌شود که در «هر دو
  نیمه» PF و میانگین R را نسبت به پیکربندی قبلی بهبود دهد.
- قاعده‌ی پذیرش نهایی (§۹، روی تست یک‌باره): PF ≥ 1.15، n ≥ 300،
  کران پایین CI90 بوت‌استرپ بلوکی روزانه > 1، سود در اکثر سال‌ها؛
  برآورده نشد ⇒ «مزیتی تأیید نشد» — معیارها شل نمی‌شوند.

اجرا:
    python src/price_action_eval.py dev      # لایه‌ها + پایه‌ی تصادفی روی dev
    python src/price_action_eval.py final    # پیکربندی بازمانده، یک‌بار روی 2024-26
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import profit_factor
from price_action import (CONFIG, backtest_trades, generate_signals,
                          load_1m_from_zips, make_random_signals,
                          net_R_at_flat_bps)

RAW_OLD = Path("data/raw_hist_old")   # zipهای سالانه 2000-2023
RAW_NEW = Path("data/raw_hist")       # zipهای 2024/2025 + ماهانه 2026
PROCESSED = Path("data/processed")

DEV = ("2000-01-01", "2023-12-31")
HALF_A = ("2000-01-01", "2011-12-31")
HALF_B = ("2012-01-01", "2023-12-31")
FINAL = ("2024-01-01", "2026-12-31")


def _layer_masks(signals):
    return {
        "L2_pattern": pd.Series(True, index=signals.index),
        "L3_dir": signals["dir_ok"],
        "L4_dir_zone": signals["dir_ok"] & signals["zone_ok"],
    }


def _restrict(signals, window):
    lo = pd.Timestamp(window[0], tz="UTC")
    hi = pd.Timestamp(window[1], tz="UTC")
    t = pd.to_datetime(signals["time"]).dt.tz_localize("UTC")
    return signals[(t >= lo) & (t < hi)].reset_index(drop=True)


def _metrics(trades):
    if len(trades) == 0:
        return {"n": 0, "pf": np.nan, "win": np.nan, "meanR": np.nan,
                "timeout_pct": np.nan}
    net = trades["net_R"]
    return {
        "n": len(trades),
        "pf": profit_factor(net),
        "win": float((net > 0).mean()),
        "meanR": float(net.mean()),
        "timeout_pct": float((trades["exit_reason"] == "timeout").mean() * 100),
    }


def _fmt(m):
    if m["n"] == 0:
        return "n=0"
    return (f"n={m['n']:>5}  PF={m['pf']:>6.3f}  win={m['win']:.3f}  "
            f"meanR={m['meanR']:+.4f}  timeout%={m['timeout_pct']:.1f}")


def run_layers(window_signals, comp, label):
    print(f"\n{'=' * 76}\n{label}\n{'=' * 76}")
    masks = _layer_masks(window_signals)
    results = {}
    for name, mask in masks.items():
        sigs = window_signals[mask].reset_index(drop=True)
        trades = backtest_trades(sigs, comp)
        m = _metrics(trades)
        results[name] = (m, trades)
        print(f"{name:<14} {_fmt(m)}")

    # تفکیک الگو (فقط گزارش؛ معیار بقا روی کل لایه است)
    for pat in ("pin", "engulf"):
        sigs = window_signals[
            window_signals["is_pin"] if pat == "pin" else window_signals["is_engulf"]
        ].reset_index(drop=True)
        trades = backtest_trades(sigs, comp)
        print(f"  · {pat:<10} {_fmt(_metrics(trades))}")
    return results


def sensitivity_table(trades, name):
    print(f"\nحساسیت هزینه (مسافت ثابت معاملات) — {name}:")
    gross_pf = profit_factor(trades["gross_R"])
    print(f"  بدون هزینه:        PF={gross_pf:6.3f}")
    for bps in (1.0, 1.5, 2.0, 3.0):
        pf = profit_factor(net_R_at_flat_bps(trades, bps))
        print(f"  {bps:>4.1f} bps مسافت: PF={pf:6.3f}")


def block_bootstrap_pf(trades, n_rep=1000, seed=42):
    """بوت‌استرپ بلوکی روزانه‌ی PF (واحد: روز خروج؛ بلوک = روز)."""
    t = trades.copy()
    t["date"] = pd.to_datetime(t["exit_time"]).dt.date
    dates = np.array(sorted(t["date"].unique()))
    n_dates = len(dates)
    if n_dates < 10 or len(t) < 20:
        return {"error": "too few dates/trades", "n_dates": n_dates}
    by_date = {d: g["net_R"].values for d, g in t.groupby("date")}
    rng = np.random.default_rng(seed)
    pfs = []
    for _ in range(n_rep):
        chosen = rng.integers(0, n_dates, size=n_dates)
        sample = np.concatenate([by_date[dates[i]] for i in chosen])
        wins = sample[sample > 0].sum()
        losses = abs(sample[sample <= 0].sum())
        pfs.append(wins / losses if losses > 0 else np.inf)
    arr = np.array(pfs)
    return {
        "pf_point": profit_factor(t["net_R"]),
        "ci_low_5": float(np.percentile(arr, 5)),
        "ci_high_95": float(np.percentile(arr, 95)),
        "p_pf_gt_1": float((arr > 1.0).mean()),
        "n_dates": n_dates, "n_rep": n_rep,
    }


def per_year(trades):
    t = trades.copy()
    t["year"] = pd.to_datetime(t["exit_time"]).dt.year
    rows = []
    for y, g in t.groupby("year"):
        net = g["net_R"]
        eq = (1 + net * CONFIG_RISK).cumprod()
        rows.append({"year": y, "n": len(g),
                     "pf": profit_factor(net), "meanR": float(net.mean()),
                     "sumR": float(net.sum())})
    return pd.DataFrame(rows)


CONFIG_RISK = 0.01  # ریسک ۱٪ به‌ازای معامله — برای معادل‌سازی R با تغییرات equity


def max_drawdown_R(trades):
    eq = (1 + trades.sort_values("exit_time")["net_R"] * CONFIG_RISK).cumprod()
    return float((eq / eq.cummax() - 1).min())


def main_dev():
    print("بارگذاری 1m سال‌های 2000-2023 (از zipها) ...")
    df1m = load_1m_from_zips(RAW_OLD)
    print(f"ردیف 1m: {len(df1m):,}  ({df1m.index.min()} -> {df1m.index.max()})")
    signals, comp = generate_signals(df1m, CONFIG)
    print(f"سیگنال‌های ماشه (بدون فیلتر): {len(signals):,}")

    n_all = len(signals)
    for name, window in [("DEV کامل", DEV), ("نیمه A (2000-2011)", HALF_A),
                         ("نیمه B (2012-2023)", HALF_B)]:
        sigs = _restrict(signals, window)
        run_layers(sigs, comp, name)

    # پایه‌ی تصادفی لایه ۱ — با همان ماشین، n هم‌اندازه‌ی L2
    print(f"\n{'=' * 76}\nپایه‌ی تصادفی (لایه ۱) — 20 seed، n={n_all}\n{'=' * 76}")
    pfs = []
    sigs_dev = _restrict(signals, DEV)
    for seed in range(20):
        rs = _restrict(make_random_signals(comp, n=len(sigs_dev), seed=seed), DEV)
        m = _metrics(backtest_trades(rs, comp))
        pfs.append(m["pf"])
    pfs = np.array(pfs)
    print(f"PF تصادفی: median={np.median(pfs):.3f}  "
          f"p10={np.percentile(pfs, 10):.3f}  p90={np.percentile(pfs, 90):.3f}")

    # حساسیت هزینه روی L2 (کل dev)
    l2 = _restrict(signals, DEV)
    l2_trades = backtest_trades(l2, comp)
    sensitivity_table(l2_trades, "L2 روی کل dev")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    l2_trades.to_parquet(PROCESSED / "p2_dev_L2_trades.parquet")
    print(f"\nذخیره: {PROCESSED / 'p2_dev_L2_trades.parquet'}")


def main_final(layer_name):
    print("بارگذاری 1m سال‌های 2024-2026 (از zipها) ...")
    df1m = load_1m_from_zips(RAW_NEW)
    print(f"ردیف 1m: {len(df1m):,}  ({df1m.index.min()} -> {df1m.index.max()})")
    signals, comp = generate_signals(df1m, CONFIG)
    masks = _layer_masks(signals)
    mask = masks[layer_name]
    sigs = signals[mask].reset_index(drop=True)
    print(f"سیگنال‌های {layer_name}: {len(sigs):,}")
    trades = backtest_trades(sigs, comp)
    m = _metrics(trades)
    print(f"\n{'=' * 76}\nتست نهایی یک‌باره ({layer_name}) — 2024-01-01..2026-11-13\n{'=' * 76}")
    print(_fmt(m))
    print(f"maxDD (ریسک ۱٪): {max_drawdown_R(trades) * 100:.2f}%")

    bs = block_bootstrap_pf(trades)
    print(f"\nبوت‌استرپ بلوکی روزانه (1000 تکرار، n_dates={bs.get('n_dates')}):")
    print(f"  PF نقطه‌ای={bs['pf_point']:.3f}  CI90=[{bs['ci_low_5']:.3f}, "
          f"{bs['ci_high_95']:.3f}]  P(PF>1)={bs['p_pf_gt_1']:.2%}")

    print("\nتفکیک سالانه:")
    print(per_year(trades).to_string(index=False))

    sensitivity_table(trades, layer_name)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / f"p2_final_{layer_name}_trades.parquet"
    trades.to_parquet(out)
    print(f"\nذخیره: {out}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode == "dev":
        main_dev()
    elif mode == "final":
        layer = sys.argv[2] if len(sys.argv) > 2 else "L2_pattern"
        main_final(layer)
    else:
        raise SystemExit("usage: price_action_eval.py dev | final [layer]")
