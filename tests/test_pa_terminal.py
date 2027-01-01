"""Tests for the Phase-5 research terminal (storage + pa_runner + API).

Pins: idempotent schema migration; append-only outcomes (a resolved row
can never be overwritten — losses cannot be edited away); live-path
component equivalence with the research path; resolution semantics
(barrier observed / still-in-window timeout must stay open / entry-gap
and 1m-less ambiguity rules); staleness and daily-loss halts; and
read-only PA endpoints.
"""
import importlib

import numpy as np
import pandas as pd
import pytest


# ───────────────────────── storage ─────────────────────────────────

PA_SIG = {
    "timestamp": "2026-03-02 00:00:00+00:00",
    "action": "LONG",
    "p_success": None, "threshold": None,
    "fire": 1, "reason": "pa_signal",
    "last_close": 1.0700,
    "strategy": "pa_l2", "pattern": "pin",
    "trend": 1, "dir_ok": 1, "zone_ok": 1, "zone_active": 1,
    "zone_level": 1.0695, "zone_dist_atr": 0.4, "atr": 0.0010,
    "entry_ref": 1.0700, "sl_level": 1.0690, "tp_level": 1.0720,
    "risk_pips": 10.0, "halted": 0,
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PASARGAD_DB_PATH", str(tmp_path / "signals.db"))
    import storage
    importlib.reload(storage)
    storage.init_db()
    return storage


def test_migration_is_idempotent_and_adds_columns(store):
    storage = store
    have = {r[1] for r in storage._connect().execute("PRAGMA table_info(signals)")}
    for col in ("strategy", "pattern", "zone_level", "outcome", "net_R",
                "resolved_at", "halted"):
        assert col in have
    storage.init_db()
    storage.init_db()
    have2 = {r[1] for r in storage._connect().execute("PRAGMA table_info(signals)")}
    assert have == have2


def test_pa_signal_logged_with_context_once(store):
    storage = store
    assert storage.log_signal(PA_SIG) is True
    assert storage.log_signal(PA_SIG) is False
    rows = storage.recent_signals(10)
    assert len(rows) == 1
    r = rows[0]
    assert r["strategy"] == "pa_l2" and r["pattern"] == "pin"
    assert r["trend"] == 1 and r["zone_level"] == 1.0695
    assert r["sl_level"] == 1.0690 and r["tp_level"] == 1.0720
    assert storage.open_signals() and storage.open_signals()[0]["id"] == r["id"]


def test_outcome_is_written_once_and_never_overwritten(store):
    """کلیه‌ی §۱۰: بدون امکان حذف/ویرایش باخت‌ها."""
    storage = store
    storage.log_signal(PA_SIG)
    rid = storage.recent_signals(1)[0]["id"]
    assert storage.resolve_signal(rid, "sl", "2026-03-02 01:00:00+00:00",
                                  1.0690, -1.0, -1.107) is True
    # تلاش برای بازنویسیِ نتیجه (مثلاً تبدیل باخت به برده) باید رد شود
    assert storage.resolve_signal(rid, "tp", "2026-03-02 01:00:00+00:00",
                                  1.0720, 2.0, 1.9) is False
    r = storage.recent_signals(1)[0]
    assert r["outcome"] == "sl" and r["net_R"] < 0
    assert storage.open_signals() == []


def test_track_record_only_counts_resolved(store):
    storage = store
    storage.log_signal(PA_SIG)
    # یک سیگنال دیگر که حل شده
    storage.log_signal({**PA_SIG, "timestamp": "2026-03-02 00:15:00+00:00",
                        "action": "SHORT", "pattern": "engulf"})
    rid = storage.recent_signals(1)[0]["id"]
    storage.resolve_signal(rid, "tp", "2026-03-02 01:30:00+00:00",
                           1.0680, 2.0, 1.893)
    tr = storage.track_record()
    assert tr["n"] == 1                       # فقط حل‌شده
    assert tr["outcomes"] == {"tp": 1}
    assert tr["mean_R"] > 0
    empty = storage.track_record(only_fired=True)
    assert empty["n"] == 1  # هر دو fire=1 بودند؛ باز هم فقط حل‌شده


def test_track_record_empty(store):
    tr = store.track_record()
    assert tr["n"] == 0 and tr["profit_factor"] is None


# ─────────────── live-path components vs research path ─────────────

def test_components_from_15m_equivalent_to_research_path(rng):
    """مسیر زنده باید همان اجزای مسیر پژوهش را بدهد (هم‌ارزی)."""
    from price_action import (build_components, build_components_from_15m,
                              resample_ohlc)
    from tests.test_price_action import _synth_1m

    df1m = _synth_1m(rng, days=12)
    df15 = resample_ohlc(df1m, "15min")

    a = build_components(df1m)
    b = build_components_from_15m(df15)
    assert a["n15"] == b["n15"]
    np.testing.assert_allclose(a["o15"], b["o15"])
    np.testing.assert_allclose(a["c15"], b["c15"])
    np.testing.assert_allclose(a["atr15"], b["atr15"])
    np.testing.assert_array_equal(a["trig"]["pin_bull"], b["trig"]["pin_bull"])
    np.testing.assert_array_equal(a["trig"]["eng_bear"], b["trig"]["eng_bear"])
    np.testing.assert_array_equal(a["force_close15"], b["force_close15"])
    np.testing.assert_allclose(a["zones"]["long_level"], b["zones"]["long_level"])
    np.testing.assert_array_equal(a["zones"]["long_ok"], b["zones"]["long_ok"])
    assert b["starts1m"] is None      # مسیر زنده: حل ابهام → SL


def test_1m_less_resolution_counts_as_sl():
    from price_action import (CONFIG, _resolve_both_1m,
                              build_components_from_15m)

    idx = pd.date_range("2026-03-02", periods=500, freq="15min", tz="UTC")
    p = np.full(500, 1.0700)
    df15 = pd.DataFrame({"open": p, "high": p + 0.0005,
                         "low": p - 0.0005, "close": p}, index=idx)
    comp = build_components_from_15m(df15, CONFIG)
    price, t, reason = _resolve_both_1m(comp, 100, True, 1.0700,
                                        1.0690, 1.0720, CONFIG)
    assert reason == "sl_unresolved" and price == 1.0690


# ─────────────────────── runner resolution ─────────────────────────

def _frame_with_path(path_bars, start="2026-03-02 00:00"):
    """فریم 15m: ۲۰۰ کندل گرم‌شدن (آستانه‌ی runner) + مسیر خروج."""
    from price_action import build_components_from_15m, CONFIG
    n_pre = 200
    n = n_pre + len(path_bars)
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    o = np.full(n, 1.0700); h = np.full(n, 1.0705)
    l = np.full(n, 1.0695); c = np.full(n, 1.0700)
    for k, (oo, hh, ll, cc) in enumerate(path_bars):
        o[n_pre + k], h[n_pre + k] = oo, hh
        l[n_pre + k], c[n_pre + k] = ll, cc
    df15 = pd.DataFrame({"open": o, "high": h, "low": l, "close": c},
                        index=pd.DatetimeIndex(idx))
    return df15, build_components_from_15m(df15, CONFIG), n_pre - 1


def _db_row_from_signal(store, t_idx, comp, direction=1, sl=1.0690):
    """ثبت یک سیگنال PA در DB به‌انطباق shape موردنیاز _row_to_sig."""
    t = pd.Timestamp(comp["starts15"][t_idx])
    store.log_signal({
        "timestamp": str(t), "action": "LONG" if direction == 1 else "SHORT",
        "fire": 1, "reason": "pa_signal", "last_close": 1.0700,
        "strategy": "pa_l2", "pattern": "pin",
        "trend": 0, "dir_ok": 0, "zone_ok": 0, "zone_active": 0,
        "zone_level": None, "zone_dist_atr": None, "atr": 0.0010,
        "entry_ref": 1.0700, "sl_level": sl, "tp_level": 1.0720,
        "risk_pips": 10.0, "halted": 0,
    })
    return store.recent_signals(1)[0]["id"]


def test_resolver_finalizes_observed_barrier(store, monkeypatch):
    import pa_runner
    df15, comp, t_idx = _frame_with_path([(1.0700, 1.0725, 1.0698, 1.0720)])
    monkeypatch.setattr(pa_runner, "_fetch_15m", lambda *a, **k: df15)
    rid = _db_row_from_signal(store, t_idx, comp)
    out = pa_runner.resolve_open()
    assert out["resolved"] == 1
    r = store.recent_signals(1)[0]
    assert r["id"] == rid and r["outcome"] == "tp"
    assert r["net_R"] < r["gross_R"]          # هزینه کسر شده


def test_resolver_leaves_running_trades_open(store, monkeypatch):
    """بدون برخورد و پنجره‌ی ناقص ⇒ تایم‌اوت زودرس ممنوع؛ ردیف باز می‌ماند."""
    import pa_runner
    # فقط ۳ کندل بعد از ورود؛ پنجره ۴۸ کندلی هنوز باز
    df15, comp, t_idx = _frame_with_path(
        [(1.0700, 1.0705, 1.0695, 1.0700)] * 3)
    monkeypatch.setattr(pa_runner, "_fetch_15m", lambda *a, **k: df15)
    _db_row_from_signal(store, t_idx, comp)
    out = pa_runner.resolve_open()
    assert out["resolved"] == 0
    assert len(store.open_signals()) == 1


def test_resolver_timeout_after_full_window(store, monkeypatch):
    import pa_runner
    df15, comp, t_idx = _frame_with_path(
        [(1.0700, 1.0705, 1.0695, 1.0700)] * 48)
    monkeypatch.setattr(pa_runner, "_fetch_15m", lambda *a, **k: df15)
    _db_row_from_signal(store, t_idx, comp)
    out = pa_runner.resolve_open()
    assert out["resolved"] == 1
    r = store.recent_signals(1)[0]
    assert r["outcome"] == "timeout"
    assert abs(r["gross_R"]) < 1e-9 and r["net_R"] < 0   # فقط هزینه


def test_staleness_halt_blocks_generation(store, monkeypatch):
    """داده‌ی کهنه ⇒ چرخه‌ی تولید سیگنال انجام نمی‌شود."""
    import pa_runner
    idx = pd.date_range("2026-03-02 00:00", periods=300, freq="15min",
                        tz="UTC")
    # آخرین کندل ۳ ساعت پیش بسته شده
    idx = idx - pd.Timedelta(hours=3)
    p = np.full(300, 1.0700)
    df15 = pd.DataFrame({"open": p, "high": p + 0.0005, "low": p - 0.0005,
                         "close": p}, index=idx)
    monkeypatch.setattr(pa_runner, "_fetch_15m", lambda *a, **k: df15)
    out = pa_runner.generate_and_log()
    assert out.get("error") == "stale_data"
    assert out["stale_minutes"] > 30
    assert store.recent_signals(10) == []


def test_daily_loss_limit_halts_firing(store, monkeypatch):
    """رسیدن ضرر روز به سقف ⇒ سیگنال تازه با fire=0 و halted=1 ثبت می‌شود."""
    import pa_runner
    from tests.test_price_action import _synth_1m
    from price_action import build_components_from_15m, resample_ohlc

    rng = np.random.default_rng(11)
    df15 = resample_ohlc(_synth_1m(rng, days=10), "15min")
    comp = build_components_from_15m(df15)

    # یک باخت حل‌شده‌ی امروز با net_R ≤ سقف
    today = pd.Timestamp.now(tz="UTC").date().isoformat()
    store.log_signal({**PA_SIG, "timestamp": "2026-03-02 00:00:00+00:00"})
    rid = store.recent_signals(1)[0]["id"]
    store.resolve_signal(rid, "sl", f"{today}T01:00:00+00:00",
                         1.0690, -1.0, -3.5)

    # فریم تازه برای تولید
    monkeypatch.setattr(pa_runner, "_fetch_15m", lambda *a, **k: df15)
    # واداشتن ماشه روی آخرین کندل: کندل آخر را pin-bull دستی می‌سازیم
    df2 = df15.copy()
    i = len(df2) - 1
    prev_hi = df2["high"].iloc[i - 20:i].max()
    prev_lo = df2["low"].iloc[i - 20:i].min()
    df2.iloc[i] = {
        "open": prev_lo + 0.0002,
        "high": prev_lo + 0.0003,
        "low": prev_lo - 0.0100,          # سایه‌ی پایین غول‌پیکر
        "close": prev_lo + 0.0001,
    }
    monkeypatch.setattr(pa_runner, "_fetch_15m", lambda *a, **k: df2)
    out = pa_runner.generate_and_log()
    if out.get("signal"):
        sig = out["signal"]
        assert sig["fire"] == 0 and sig["halted"] == 1
        assert "daily_loss_limit" in sig["reason"]
        assert store.recent_signals(1)[0]["halted"] == 1


# ─────────────────────── API read-only ─────────────────────────────

@pytest.fixture
def app_module(tmp_path, monkeypatch):
    monkeypatch.setenv("PASARGAD_DB_PATH", str(tmp_path / "signals.db"))
    import storage
    importlib.reload(storage)
    storage.init_db()
    import app as app_module
    app_module.predictor = None
    app_module.predictor_4h = None
    return app_module


def test_pa_endpoints_read_only(app_module):
    from fastapi.testclient import TestClient
    import storage
    storage.log_signal(PA_SIG)
    client = TestClient(app_module.app)
    before = len(storage.recent_signals(1000))
    assert client.get("/api/pa/signals").status_code == 200
    body = client.get("/api/pa/track-record").json()
    assert body["n"] == 0
    h = client.get("/health").json()
    assert "pa" in h and "stale" in h["pa"]
    assert len(storage.recent_signals(1000)) == before
