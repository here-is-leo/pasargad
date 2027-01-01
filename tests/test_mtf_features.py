"""Behavior tests for the shared MTF builders (src/mtf_features.py)."""
import numpy as np
import pandas as pd

from mtf_features import add_mtf_1h_features, add_mtf_4h_features


def _ohlc(idx, rng):
    close = 1.0800 + np.cumsum(rng.normal(0, 0.0008, len(idx)))
    open_ = close + rng.normal(0, 0.0004, len(idx))
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.0005, len(idx)))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.0005, len(idx)))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}, index=idx
    )


def test_add_mtf_1h_features_schema_and_completed_candles(rng):
    idx = pd.date_range("2024-01-01", periods=2400, freq="1h", tz="UTC")
    raw = _ohlc(idx, rng)
    df = add_mtf_1h_features(raw)

    for prefix in ("tf4h", "tf1d", "tf3d"):
        for suffix in ("ret_1", "ret_3", "vol_10", "dist_ma_10", "range_pos"):
            assert f"{prefix}_{suffix}" in df.columns
    assert not df.isna().any().any()

    # tf4h value at t must come from the last 4h candle fully closed before t
    t = df.index[-50]
    htf = (
        raw.resample("240min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    completed = htf.index[htf.index <= t - pd.Timedelta(minutes=240)]
    expected = np.log(htf["close"].loc[completed[-1]]) - np.log(
        htf["close"].loc[completed[-2]]
    )
    assert abs(df.loc[t, "tf4h_ret_1"] - expected) < 1e-12


def test_add_mtf_4h_features_schema_and_completed_candles(rng):
    idx = pd.date_range("2024-01-01", periods=1200, freq="4h", tz="UTC")
    raw = _ohlc(idx, rng)
    df = add_mtf_4h_features(raw)

    for prefix in ("tf12h", "tf1d", "tf2d"):
        for suffix in ("ret_1", "ret_3", "vol_10", "dist_ma_10", "range_pos"):
            assert f"{prefix}_{suffix}" in df.columns
    assert not df.isna().any().any()

    # tf12h value at t must come from the last 12h candle closed before t
    t = df.index[-50]
    htf = (
        raw.resample("720min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    completed = htf.index[htf.index <= t - pd.Timedelta(minutes=720)]
    expected = np.log(htf["close"].loc[completed[-1]]) - np.log(
        htf["close"].loc[completed[-2]]
    )
    assert abs(df.loc[t, "tf12h_ret_1"] - expected) < 1e-12


def test_primary_breakout_shared_definition_matches_spec():
    """The canonical primary_breakout (src/primary_signals.py) must
    reproduce the exact semantics every local copy had."""
    from primary_signals import primary_breakout

    n = 40
    idx = pd.date_range("2026-01-05", periods=n, freq="5min", tz="UTC")
    df = pd.DataFrame({
        "open": np.full(n, 1.0),
        "high": np.concatenate([np.full(19, 1.0), [1.1], np.full(20, 1.0)]),
        "low": np.full(n, 0.9),
        "close": np.concatenate([np.full(19, 1.0), [1.1], np.full(20, 1.0)]),
    }, index=idx)
    out = primary_breakout(df, lookback=15)
    # bar 19 closes above the prior 15-bar high (all 1.0) -> +1 there only
    assert out.iloc[19] == 1
    assert (out == 1).sum() == 1
    assert (out == -1).sum() == 0
