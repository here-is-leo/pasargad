"""Predictor plumbing tests (server/predictor.py).

A tiny LightGBM model is trained on synthetic frames purely to exercise
the prediction plumbing (feature alignment, purity, staleness policy).
Its outputs are never market results and never reported as such.
"""
import copy
import pickle

import numpy as np
import pandas as pd
import lightgbm as lgb
import pytest

from features_v2_mtf_only import build_extended_features_mtf_only


def _raw_with_breakout(rng, age=0, n=3000):
    """Synthetic 5m OHLC with a forced 15-bar-high breakout `age` bars
    before the end; the bars after it stay inside its range so no later
    breakout occurs."""
    idx = pd.date_range("2026-01-05 00:00", periods=n, freq="5min", tz="UTC")
    close = 1.0700 + np.cumsum(rng.normal(0, 0.0004, n))
    open_ = close + rng.normal(0, 0.0002, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.0003, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.0003, n))
    raw = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}, index=idx
    )

    pos = n - 1 - age
    prev_high = raw["high"].iloc[pos - 15:pos].max()
    raw.iloc[pos] = {
        "open": prev_high - 0.0005,
        "high": prev_high + 0.0020,
        "low": prev_high - 0.0010,
        "close": prev_high + 0.0021,   # close > 15-bar high -> breakout
    }
    # keep later bars inside the breakout bar's shadow
    anchor = prev_high + 0.0005
    for j in range(pos + 1, n):
        c = anchor + (0.0001 if (j % 2 == 0) else -0.0001)
        raw.iloc[j] = {"open": c, "high": c + 0.0001,
                       "low": c - 0.0001, "close": c}
    return raw


def _train_bundle(tmp_path, raw):
    df = build_extended_features_mtf_only(raw)
    feats = [c for c in df.columns
             if c not in {"primary_direction", "meta_target", "meta_p", "fold"}
             and np.issubdtype(df[c].dtype, np.number)]
    # Arbitrary synthetic target: plumbing test only, never a market result.
    y = (df["ret_1"] > 0).astype(int)
    model = lgb.train(
        {"objective": "binary", "verbose": -1, "seed": 42,
         "num_leaves": 7, "max_depth": 3},
        lgb.Dataset(df[feats], label=y), num_boost_round=5,
    )
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump({
            "model": model, "features": feats, "lookback": 15,
            "threshold": 0.60, "tp_mult": 2.0, "sl_mult": 2.0,
            "horizon": 18, "trained_at": "2027-01-01T00:00:00+00:00",
            "training_rows": len(df),
        }, f)
    return path


@pytest.fixture
def bundle(rng, tmp_path):
    raw = _raw_with_breakout(rng, age=0)
    return _train_bundle(tmp_path, raw), raw


@pytest.fixture
def stale_bundle(rng, tmp_path):
    raw = _raw_with_breakout(rng, age=2)
    return _train_bundle(tmp_path, raw), raw


def _make_predictor(bundle_path, raw):
    import predictor as predictor_module
    p = predictor_module.Predictor(model_path=str(bundle_path))
    p.fetch_latest_data = lambda period="60d", cache_seconds=60: raw.copy()
    return p


def test_predict_latest_is_pure(bundle):
    """No predictor attribute may change across calls (Phase 0: the
    in-memory _last_fired_ts made GETs mutate later fire decisions)."""
    model_path, raw = bundle
    p = _make_predictor(model_path, raw)

    def snapshot():
        return copy.deepcopy({
            k: v for k, v in p.__dict__.items()
            if k not in ("model", "_raw_cache", "_raw_cache_ts", "_raw_cache_period")
        })

    before = snapshot()
    s1 = p.predict_latest()
    s2 = p.predict_latest()
    assert snapshot() == before
    assert s1 == s2
    assert s1["action"] == "LONG"          # forced breakout detected
    assert s1["age_candles"] == 0


def test_fire_decision_is_recomputed_not_remembered(bundle, monkeypatch):
    """Same candle, same inputs -> identical fire decision on every call
    (dedup of LOGGED rows belongs to storage, not to the predictor)."""
    model_path, raw = bundle
    p = _make_predictor(model_path, raw)
    outs = [p.predict_latest() for _ in range(3)]
    assert outs[0] == outs[1] == outs[2]


# ── unified one-candle semantics (Phase 1) ─────────────────────────

def test_stale_signal_is_reported_but_never_fired(stale_bundle):
    """A breakout older than the last completed candle must never be
    issued with an old entry price (Phase-0 bug: 'old signal, old price')."""
    model_path, raw = stale_bundle
    p = _make_predictor(model_path, raw)
    out = p.predict_latest()
    assert out["action"] == "LONG"
    assert out["age_candles"] == 2
    assert out["fire"] is False
    assert "stale" in out["reason"]
    # no actionable prices on a stale signal
    for key in ("entry", "tp", "sl", "position"):
        assert key not in out


def test_fresh_signal_prices_come_from_last_candle(bundle):
    model_path, raw = bundle
    p = _make_predictor(model_path, raw)
    out = p.predict_latest()
    assert out["age_candles"] == 0
    assert out["entry"] == pytest.approx(float(raw["close"].iloc[-1]))
    assert out["tp"] > out["entry"] > out["sl"]     # LONG: tp above, sl below
    assert out["horizon_minutes"] == 90


def test_forecast_agrees_with_predict_on_active_signal(bundle):
    """predict and forecast must share one candle and one logic."""
    model_path, raw = bundle
    p = _make_predictor(model_path, raw)
    sig = p.predict_latest()
    fc = p.forecast_latest()
    assert fc["has_active_signal"] is True
    assert fc["signal_direction"] == sig["direction"]
    assert fc["signal_action"] == sig["action"]
    assert fc["p_success"] == pytest.approx(round(sig["p_success"], 4), abs=1e-4)


def test_forecast_is_inactive_when_signal_is_stale(stale_bundle):
    model_path, raw = stale_bundle
    p = _make_predictor(model_path, raw)
    fc = p.forecast_latest()
    assert fc["has_active_signal"] is False
    assert fc["signal_direction"] == 0
    assert fc["signal_action"] is None
    assert any(w["type"] == "stale_signal" for w in fc["warnings"])


def test_forecast_has_no_manual_probabilities(bundle):
    """p_sl = 1 - p and p_timeout = 0.15 were hard-coded fictions (their
    'probabilities' summed to 1.15) and must stay gone."""
    model_path, raw = bundle
    fc = _make_predictor(model_path, raw).forecast_latest()
    for gone in ("p_tp", "p_sl", "p_timeout"):
        assert gone not in fc


def test_cone_is_drift_free(bundle):
    """The old 0.15*ATR directional drift is gone: the cone is a pure
    ATR*sqrt(n) expansion around the current price."""
    model_path, raw = bundle
    fc = _make_predictor(model_path, raw).forecast_latest()
    assert fc["expected_mid"] == pytest.approx(fc["price"], abs=1e-9)
    for pt in fc["cone"]:
        assert pt["mid"] == pytest.approx(fc["price"], abs=1e-9)
        if pt["step"] == 0:
            # k=0: no expansion yet, all bands equal the current price
            assert pt["upper_1s"] == pt["mid"] == pt["lower_1s"]
        else:
            assert pt["upper_1s"] > pt["mid"] > pt["lower_1s"]
            assert pt["upper_2s"] > pt["upper_1s"]
