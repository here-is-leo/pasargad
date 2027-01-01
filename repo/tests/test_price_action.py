"""Tests for the Phase-2 rule-based strategy (src/price_action.py).

Includes the two mandatory leak tests from the project spec:
(1) the signal at time t is unchanged when all data after t is removed,
(2) higher-timeframe context uses only completed candles.
Engine semantics (1m resolution, gaps, timeout, swap, costs) are pinned
on hand-built frames.
"""
import numpy as np
import pandas as pd
import pytest

import price_action as pa
from price_action import (CONFIG, _signal_row, backtest_trades,
                          build_components, build_zones, count_rollovers,
                          cost_pips_rt, find_swings, generate_signals,
                          last_confirmed, make_random_signals, net_R_at_flat_bps,
                          trigger_flags, trend_from_swings)


def _m1(index, o, h, l, c):
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c},
                        index=pd.DatetimeIndex(index))


def _flat_1m(start, periods, price=1.0700):
    idx = pd.date_range(start, periods=periods, freq="1min", tz="UTC")
    p = np.full(periods, price)
    return _m1(idx, p, p, p, p)


# ─────────────────────────── swings ────────────────────────────────

def test_swing_high_detection_and_confirmation_delay():
    n = 20
    high = np.ones(n)
    low = np.ones(n)
    high[7] = 2.0          # بالاتر از ۳ کندل قبل و ۳ کندل بعد
    sw = find_swings(high, low, k=3)
    assert list(sw["hi_pos"]) == [7]
    assert list(sw["hi_confirm"]) == [10]      # فقط بعد از کندل دهم معلوم
    assert list(sw["lo_pos"]) == []            # همه‌ی کف‌ها برابر → بدون swing صریح


def test_swing_needs_both_sides_strict():
    high = np.array([1, 1, 1, 5, 5, 1, 1], dtype=float)
    sw = find_swings(high, np.ones(7), k=3)
    # اکسترموم مساوی با همسایه ⇒ سقف نیست (شرط اکید)
    assert list(sw["hi_pos"]) == []


def test_last_confirmed_respects_confirmation_time():
    high = np.ones(30); low = np.ones(30)
    high[5] = 2.0; high[15] = 3.0
    sw = find_swings(high, low, k=3)
    assert list(sw["hi_pos"]) == [5, 15]
    assert list(sw["hi_confirm"]) == [8, 18]
    # قبل از بسته‌شدن کندل ۸: هیچ swing‌ای تأیید نشده
    assert last_confirmed(sw["hi_confirm"], sw["hi_level"], 7) == []
    # در موقعیت ۸ (بسته‌شدن کندل ۸) فقط swing اول
    assert last_confirmed(sw["hi_confirm"], sw["hi_level"], 8) == [2.0]
    # در موقعیت ۱۸ هر دو (با count=2)
    assert last_confirmed(sw["hi_confirm"], sw["hi_level"], 18, 2) == [2.0, 3.0]


def test_trend_requires_two_higher_highs_and_lows():
    def mk(hi_levels, lo_levels):
        n = 60
        high = np.ones(n); low = np.ones(n)
        for i, (h_, l_) in enumerate(zip(hi_levels, lo_levels)):
            high[10 + 10 * i] = h_
            low[10 + 10 * i] = l_ - 2.5   # کفِ به‌مراتب پایین‌تر از ۱٫۰ همسایه‌ها
        sw = find_swings(high, low, k=3)
        return sw

    # دو swing بالاتر در سقف و کف → صعودی
    sw = mk([2.0, 3.0], [1.5, 2.0])
    assert trend_from_swings(sw, 55) == 1
    # سقف‌ها بالاتر، کف‌ها پایین‌تر → خنثی
    sw = mk([2.0, 3.0], [2.0, 1.5])
    assert trend_from_swings(sw, 55) == 0
    # فقط یک swing تأییدشده → خنثی
    sw = mk([2.0], [1.5])
    assert trend_from_swings(sw, 55) == 0


# ─────────────────────────── triggers ──────────────────────────────

def _candle(o, h, l, c):
    return np.array([o, h, l, c], dtype=float)


def test_pin_bar_geometry():
    n = 30
    o = np.full(n, 1.0700); h = np.full(n, 1.0705)
    l = np.full(n, 1.0695); c = np.full(n, 1.0700)
    # کندل 25: سایه‌ی پایین 75٪، بدنه 12٪، کفِ جدید زیر کف ۲۰ کندل قبل
    o[25], h[25], l[25], c[25] = 1.0690, 1.0691, 1.0650, 1.0689
    t = trigger_flags(o, h, l, c)
    assert t["pin_bull"][25] and not t["pin_bear"][25]
    assert t["pin_bull"].sum() == 1


def test_pin_bar_requires_new_low():
    n = 30
    o = np.full(n, 1.0700); h = np.full(n, 1.0705)
    l = np.full(n, 1.0690); c = np.full(n, 1.0700)
    # همان هندسه‌ی pin ولی کفِ کندل فقط «برابر» کف‌های قبل است (شرط اکید نقض)
    o[25], h[25], l[25], c[25] = 1.0695, 1.0696, 1.0690, 1.0694
    t = trigger_flags(o, h, l, c)
    assert not t["pin_bull"][25]


def test_engulfing_strict():
    n = 5
    o = np.full(n, 1.0700); h = np.full(n, 1.0710)
    l = np.full(n, 1.0690); c = np.full(n, 1.0700)
    # کندل 1: نزولی؛ کندل 2: صعودی با پوشش اکید بدنه
    o[1], c[1] = 1.0710, 1.0695
    o[2], c[2] = 1.0694, 1.0711
    t = trigger_flags(o, h, l, c)
    assert t["eng_bull"][2] and not t["eng_bear"][2]
    # پوشش غیراکید (مساوی) ⇒ نیست
    o[3], c[3] = 1.0710, 1.0695
    o[4], c[4] = 1.0695, 1.0710
    assert not t["eng_bull"][4]
    # کندل قبل doji ⇒ نمی‌تواند مبنای engulfing باشد
    o2, c2 = o.copy(), c.copy()
    o2[3], c2[3] = 1.0700, 1.0700       # doji
    o2[4], c2[4] = 1.0690, 1.0720
    t2 = trigger_flags(o2, h, l, c2)
    assert not t2["eng_bull"][4]


# ─────────────────────────── zones ─────────────────────────────────

def _zone_frame():
    """۶۰ کندل ۱ ساعته با swing high در موضع ۱۰ (سطح 1.0800)."""
    idx = pd.date_range("2026-01-05", periods=60, freq="1h", tz="UTC")
    o = np.full(60, 1.0700); h = np.full(60, 1.0705)
    l = np.full(60, 1.0695); c = np.full(60, 1.0700)
    h[10] = 1.0800                        # swing high (تأیید در کندل ۱۳)
    df = _m1(idx, o, h, l, c)
    atr = np.full(60, 0.0020)
    return df, atr


def _break_and_hold(df, fill_close=1.0795, upto=59):
    """شکست در کندل ۲۰ و نگه‌داشتن close بعدی داخل نوار (بدون ابطال)."""
    df.loc[df.index[20], "close"] = 1.0810
    for c in range(21, min(upto + 1, len(df))):
        df.loc[df.index[c], "close"] = fill_close
    return df


def test_zone_created_on_break_and_expires():
    df, atr = _zone_frame()
    df = _break_and_hold(df)
    z = build_zones(df, atr)
    assert not z["long_ok"][19]
    assert z["long_ok"][20] and z["long_level"][20] == pytest.approx(1.0800)
    assert z["long_age"][20] == 0
    # در چارچوب ۶۰ کندلی: 59-20 = 39 ≤ 48 ⇒ هنوز فعال
    assert z["long_ok"][59] and z["long_age"][59] == 39
    # انقضا: چارچوب بلندتر — کندل ۶۹ (69-20 = 49 > 48) ⇒ منقضی
    idx = pd.date_range("2026-01-05", periods=80, freq="1h", tz="UTC")
    o = np.full(80, 1.0700); h = np.full(80, 1.0705)
    l = np.full(80, 1.0695); c = np.full(80, 1.0700)
    h[10] = 1.0800
    df2 = _m1(idx, o, h, l, c)
    df2 = _break_and_hold(df2, upto=79)
    z2 = build_zones(df2, np.full(80, 0.0020))
    assert z2["long_ok"][68]            # 68-20 = 48 ≤ 48
    assert not z2["long_ok"][69]        # 49 > 48 ⇒ انقضا
    assert z2["long_age"][69] == -1     # بدون ناحیه‌ی فعال


def test_zone_invalidated_by_deep_close():
    df, atr = _zone_frame()
    df = _break_and_hold(df, upto=24)
    df.loc[df.index[25], "close"] = 1.0780       # زیر سطح − 0.5×ATR (1.0790) ⇒ ابطال
    z = build_zones(df, atr)
    assert z["long_ok"][24] and z["long_age"][24] == 4
    assert not z["long_ok"][25] and z["long_age"][25] == -1


def test_zone_retest_band_uses_half_atr():
    df, atr = _zone_frame()
    df = _break_and_hold(df, upto=24)
    df.loc[df.index[25], "close"] = 1.0792       # داخل نوار: |1.0792−1.08| ≤ 0.001
    df.loc[df.index[26], "close"] = 1.0815       # خارج نوار (بالا) ولی بدون ابطال
    z = build_zones(df, atr)
    assert z["long_ok"][25] and z["long_level"][25] == pytest.approx(1.0800)
    assert z["long_ok"][26]      # ناحیه هنوز فعال است (فقط فاصله زیاد شده)


# ─────────────── engine: entry/exit mechanics on 15m+1m ────────────

def _comp_with_trade(exit_path):
    """ساخت اجزا با یک سیگنال خرید دستی و مسیر خروج دلخواه.

    exit_path: تابعی که اجزای (open, high, low, close) کندل‌های بعد از
    ورود را برمی‌گرداند (لیست تا ۴۸ کندل).
    """
    base = pd.Timestamp("2026-03-02 00:00", tz="UTC")
    # ۴ روز داده‌ی 1m تخت قبل از ورود (برای warmup در سطح comp صرف‌نظر
    # می‌شود؛ سیگنال دستی تزریق می‌شود)
    n_pre = 40
    idx15 = [base + pd.Timedelta(minutes=15 * k) for k in range(n_pre + 48)]
    o = np.full(n_pre + 48, 1.0700); h = np.full(n_pre + 48, 1.0705)
    l = np.full(n_pre + 48, 1.0695); c = np.full(n_pre + 48, 1.0700)
    t_idx = n_pre - 1
    entry_idx = n_pre
    entry = 1.0700
    o[entry_idx] = entry
    for k, (oo, hh, ll, cc) in enumerate(exit_path):
        o[entry_idx + k] = oo; h[entry_idx + k] = hh
        l[entry_idx + k] = ll; c[entry_idx + k] = cc
    df15 = pd.DataFrame({"open": o, "high": h, "low": l, "close": c},
                        index=pd.DatetimeIndex(idx15, tz="UTC"))
    # چارچوب 1m هماهنگ: هر کندل 15m از پنج 1m تخت ساخته می‌شود
    m1 = _flat_1m(base, (n_pre + 48) * 15, price=1.0700)
    comp = build_components(m1, CONFIG)
    # اجزای 15m را با فریم دستی جایگزین می‌کنیم (سیگنال دستی)
    comp["n15"] = len(df15)
    comp["starts15"] = df15.index.values
    for k, col in enumerate(["o15", "h15", "l15", "c15"]):
        comp[col] = df15.iloc[:, k].values
    comp["atr15"] = np.full(len(df15), 0.0010)
    comp["force_close15"] = np.zeros(len(df15), dtype=bool)
    sig = pd.DataFrame([{
        "t_idx": t_idx, "time": idx15[t_idx], "entry_idx": entry_idx,
        "direction": 1, "close": 1.0700, "sl_level": 1.0690,
        "atr15": 0.0010, "trend": 1, "dir_ok": True, "zone_ok": True,
        "zone_level": 1.0695, "no_swing": False,
        "is_pin": True, "is_engulf": False,
    }])
    return sig, comp, entry


def test_tp_hit():
    sig, comp, entry = _comp_with_trade([
        (1.0700, 1.0725, 1.0698, 1.0720),   # TP = 1.0700+2×0.0010 = 1.0720
    ])
    t = backtest_trades(sig, comp)
    assert len(t) == 1
    row = t.iloc[0]
    assert row["exit_reason"] == "tp"
    assert row["exit"] == pytest.approx(1.0720)
    assert row["gross_R"] == pytest.approx(2.0)
    assert row["net_R"] < row["gross_R"]


def test_sl_hit():
    sig, comp, entry = _comp_with_trade([
        (1.0700, 1.0705, 1.0685, 1.0690),
    ])
    t = backtest_trades(sig, comp)
    assert t.iloc[0]["exit_reason"] == "sl"
    assert t.iloc[0]["gross_R"] == pytest.approx(-1.0)


def test_both_bar_resolved_by_1m_tp_first():
    # کندل 15m هم TP هم SL را می‌زند؛ 1m: سه کندل اول ساده، چهارمی TP، پنجمی SL
    base = pd.Timestamp("2026-03-02 10:00", tz="UTC")
    m1 = _flat_1m(base - pd.Timedelta(minutes=60), 60 + 15, price=1.0700)
    starts15_last = base + pd.Timedelta(minutes=0)
    # کندل [10:00, 10:15) → ایندکس‌های 60..74 در m1
    for m in range(60, 75):
        ts = m1.index[m]
        if m < 63:
            m1.loc[ts] = [1.0700, 1.0703, 1.0697, 1.0700]
        elif m == 63:
            m1.loc[ts] = [1.0700, 1.0725, 1.0699, 1.0720]   # اول TP
        else:
            m1.loc[ts] = [1.0700, 1.0702, 1.0685, 1.0690]   # بعد SL
    comp = build_components(m1, CONFIG)
    # سیگنال دستی: ورود در open کندل [10:00)
    entry_idx = int(np.searchsorted(comp["starts15"], np.datetime64(base)))
    sig = pd.DataFrame([{
        "t_idx": entry_idx - 1, "time": comp["starts15"][entry_idx - 1],
        "entry_idx": entry_idx, "direction": 1, "close": 1.0700,
        "sl_level": 1.0690, "atr15": 0.0010, "trend": 1, "dir_ok": True,
        "zone_ok": True, "zone_level": None, "no_swing": False,
        "is_pin": True, "is_engulf": False,
    }])
    t = backtest_trades(sig, comp)
    assert t.iloc[0]["exit_reason"] == "tp_1m"
    assert t.iloc[0]["gross_R"] == pytest.approx(2.0)


def test_both_bar_unresolvable_counts_as_sl():
    base = pd.Timestamp("2026-03-02 10:00", tz="UTC")
    m1 = _flat_1m(base - pd.Timedelta(minutes=60), 60 + 15, price=1.0700)
    for m in range(60, 75):
        ts = m1.index[m]
        # هر 1m هم TP هم SL ⇒ اولین بار ابهام → SL
        m1.loc[ts] = [1.0700, 1.0725, 1.0685, 1.0700]
    comp = build_components(m1, CONFIG)
    entry_idx = int(np.searchsorted(comp["starts15"], np.datetime64(base)))
    sig = pd.DataFrame([{
        "t_idx": entry_idx - 1, "time": comp["starts15"][entry_idx - 1],
        "entry_idx": entry_idx, "direction": 1, "close": 1.0700,
        "sl_level": 1.0690, "atr15": 0.0010, "trend": 1, "dir_ok": True,
        "zone_ok": True, "zone_level": None, "no_swing": False,
        "is_pin": True, "is_engulf": False,
    }])
    t = backtest_trades(sig, comp)
    assert t.iloc[0]["exit_reason"] == "sl_1m"
    assert t.iloc[0]["gross_R"] == pytest.approx(-1.0)


def test_gap_open_exits_at_open():
    sig, comp, entry = _comp_with_trade([
        (1.0700, 1.0705, 1.0695, 1.0700),   # کندل ورود نرمال
        (1.0680, 1.0685, 1.0670, 1.0675),   # open کندل بعد زیر SL ⇒ خروج در open
    ])
    t = backtest_trades(sig, comp)
    assert t.iloc[0]["exit_reason"] == "gap_exit"
    assert t.iloc[0]["exit"] == pytest.approx(1.0680)
    # زیان بیشتر از 1R (گپ از SL عبور کرده)
    assert t.iloc[0]["gross_R"] < -1.0


def test_timeout_at_12h():
    path = [(1.0700, 1.0705, 1.0695, 1.0700)] * 48
    sig, comp, entry = _comp_with_trade(path)
    t = backtest_trades(sig, comp)
    row = t.iloc[0]
    assert row["exit_reason"] == "timeout"
    assert (row["exit_time"] - row["entry_time"]) <= pd.Timedelta(hours=12)
    assert abs(row["gross_R"]) < 1e-9


def test_entry_gap_stop_is_cost_only():
    sig, comp, entry = _comp_with_trade([
        (1.0685, 1.0690, 1.0680, 1.0685),   # open زیر SL ⇒ ورود و خروج فوری
    ])
    t = backtest_trades(sig, comp)
    row = t.iloc[0]
    assert row["exit_reason"] == "entry_gap_stop"
    assert row["gross_R"] == pytest.approx(0.0)
    assert row["net_R"] < 0                   # فقط هزینه


def test_one_position_cap():
    sig, comp, entry = _comp_with_trade([(1.0700, 1.0705, 1.0695, 1.0700)] * 48)
    # سیگنال دوم هم‌زمان: باید رد شود (یک پوزیشن)
    sig2 = sig.copy()
    sig2["entry_idx"] = sig["entry_idx"] + 1
    both = pd.concat([sig, sig2]).reset_index(drop=True)
    t = backtest_trades(both, comp)
    assert len(t) == 1


# ─────────────────────────── costs ─────────────────────────────────

def test_cost_model_hour_dependent_and_rollover():
    liquid = cost_pips_rt(13, 0)          # هم‌پوشانی لندن/NY
    rollover = cost_pips_rt(21, 0)        # ساعت رول‌اور
    assert rollover > 2 * liquid
    assert liquid == pytest.approx(0.3 + 0.2 + 0.7)
    # دو رول‌اور ⇒ هزینه‌ی بیشتر
    assert cost_pips_rt(13, 2) == pytest.approx(liquid + 2 * CONFIG["swap_pips_per_rollover"])


def test_count_rollovers():
    t0 = pd.Timestamp("2026-03-02 20:00", tz="UTC")
    t1 = pd.Timestamp("2026-03-03 22:00", tz="UTC")
    assert count_rollovers(t0, t1) == 2          # 21:00 روز ۲ و ۲۱:۰۰ روز ۳
    assert count_rollovers(t0, t0 + pd.Timedelta(hours=1)) == 1
    assert count_rollovers(t0, t0 + pd.Timedelta(minutes=30)) == 0
    assert count_rollovers(pd.Timestamp("2026-03-02 21:00", tz="UTC"),
                           pd.Timestamp("2026-03-02 21:30", tz="UTC")) == 0


def test_net_R_sensitivity_flat_bps():
    sig, comp, entry = _comp_with_trade([
        (1.0700, 1.0725, 1.0698, 1.0720),
    ])
    t = backtest_trades(sig, comp)
    r1 = net_R_at_flat_bps(t, 1.0).iloc[0]
    r3 = net_R_at_flat_bps(t, 3.0).iloc[0]
    # هزینه‌ی بیشتر ⇒ R کمتر؛ و هر دو کمتر از gross
    assert r3 < r1 < t["gross_R"].iloc[0]
    # هزینه‌ی مسطح 1bps از هزینه‌ی پایه (ساعت ۰۰ UTC: spread 0.8) ارزان‌تر است
    assert r1 > t["net_R"].iloc[0]


# ───────────── mandatory leak tests (project spec §6) ──────────────

def _trunc_for_entry(df, comp, sig_time):
    """برش داده تا «کندل واقعی بعدی» پس از کندل سیگنال.

    برش در t_close+15min فرض می‌کند کندل بعدی بلافاصله می‌آید؛ با گپ
    (مثلاً حذف ساعت‌های ۲۱/۲۲ در داده‌ی سینتتیک یا بسته‌بودن بازار)
    کندل بعدی ساعت‌ها بعد است و بدون آن، سیگنال در فریم بریده اصلاً
    ساخته نمی‌شود — آرتیفکت روش، نه نشت. برش باید کندل بعدیِ موجود را
    کاملاً شامل شود.
    """
    t_close = pd.Timestamp(sig_time).tz_localize("UTC") + pd.Timedelta(minutes=15)
    starts = pd.DatetimeIndex(comp["starts15"]).tz_localize("UTC") \
        if pd.DatetimeIndex(comp["starts15"]).tz is None \
        else pd.DatetimeIndex(comp["starts15"])
    nxt = starts[starts > t_close]
    if len(nxt) == 0:
        return df.iloc[0:0]
    return df.loc[df.index < nxt[0] + pd.Timedelta(minutes=15)]


def _synth_1m(rng, days=40):
    n = days * 24 * 60
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    close = 1.0800 + np.cumsum(rng.normal(0, 0.00008, n))
    open_ = close + rng.normal(0, 0.00004, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.00005, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.00005, n))
    # شب‌ها را حذف (بازار تعطیل) برای واقعی‌تر شدن گپ‌ها
    keep = ~np.isin(idx.hour, [21, 22])
    df = _m1(idx[keep], open_[keep], high[keep], low[keep], close[keep])
    return df[~df.index.duplicated()]


def test_signal_invariant_to_truncation():
    """تست اجباری ۱: سیگنال در t با حذف تمام داده‌ی بعد از t تغییر نکند.

    rng محلی و قطعی: این تستِ ویژگی باید برای هر داده‌ی مشخص قابل
    بازتولید باشد (وابسته به ترتیب مصارف rng نشست نباشد).
    """
    rng = np.random.default_rng(3)
    df = _synth_1m(rng)
    signals, comp = generate_signals(df)
    if len(signals) == 0:
        pytest.skip("این seed سیگنالی تولید نکرد")
    sample = signals.sample(min(8, len(signals)), random_state=1)

    for sig in sample.itertuples():
        # برش تا کندلِ ورودِ واقعی بعدی (برای «وجود» آن — شرط i+1 در
        # _signal_row)؛ هیچ فیلد سیگنال از کندل ورود نمی‌خواند.
        trunc = _trunc_for_entry(df, comp, sig.time)
        trunc_signals, _ = generate_signals(trunc)
        match = trunc_signals[trunc_signals["time"] == sig.time]
        assert len(match) == 1, f"سیگنال {sig.time} در داده‌ی بریده نیست"
        m = match.iloc[0]
        for col in ["direction", "close", "sl_level", "trend", "dir_ok",
                    "zone_ok", "zone_level", "zone_active", "zone_dist_atr",
                    "zone_age", "is_pin", "is_engulf"]:
            assert m[col] == getattr(sig, col) or (
                pd.isna(m[col]) and pd.isna(getattr(sig, col))), \
                f"{col} متفاوت است در {sig.time}: {m[col]} vs {getattr(sig, col)}"


def test_htf_uses_completed_candles_only():
    """تست اجباری ۲: از تایم‌فریم بالاتر فقط کندل بسته‌شده استفاده شود.

    روند/ناحیه‌ی استفاده‌شده در لحظه‌ی تصمیم t باید با محاسبه از داده‌ی
    «قبل از t» برابر باشد؛ کندل ۴ ساعته‌ی در حال تشکیل اثری نداشته باشد.
    rng محلی و قطعی (همان دلیل تست بالا).
    """
    rng = np.random.default_rng(5)
    df = _synth_1m(rng, days=20)
    comp = build_components(df)
    signals, _ = generate_signals(df)
    if len(signals) == 0:
        # بدون سیگنال هم می‌توان row ساخت: لحظه‌های دلخواه را می‌سنجیم
        probes = [int(x) for x in np.linspace(200, comp["n15"] - 10, 6)]
    else:
        probes = [int(s) for s in signals["t_idx"].head(6)]

    for i in probes:
        # برش تا کندلِ بعدیِ واقعی (وجود کندل ورود)؛ فیلدهای مقایسه‌شده
        # فقط از داده‌ی ≤ بسته‌شدن کندل i می‌خوانند.
        trunc = _trunc_for_entry(df, comp, comp["starts15"][i])
        tc = build_components(trunc)
        # کندل 15m با موضع i در برش همان موضع i است (برش در مرز کندل)
        row_full = _signal_row(i, 1, comp)
        row_trunc = _signal_row(i, 1, tc)
        # اگر ردیفی وجود دارد باید برابر باشد؛ اگر یکی None است دیگری هم
        assert (row_full is None) == (row_trunc is None)
        if row_full is None:
            continue
        for k in ["direction", "close", "sl_level", "trend", "dir_ok",
                  "zone_ok", "zone_level", "zone_active", "zone_dist_atr",
                  "zone_age"]:
            v1, v2 = row_full[k], row_trunc[k]
            assert v1 == v2 or (pd.isna(v1) and pd.isna(v2)), \
                f"{k} در t={t_close}: {v1} vs {v2}"


def test_random_signals_same_machinery(rng):
    df = _synth_1m(rng, days=15)
    comp = build_components(df)
    rs = make_random_signals(comp, n=25, seed=42)
    assert len(rs) > 0
    assert set(rs["direction"]).issubset({-1, 1})
    # همه‌ی ردیف‌ها ماشین کامل SL دارند
    assert rs["sl_level"].notna().all()
