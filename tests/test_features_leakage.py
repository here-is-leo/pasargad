"""Mandatory leak tests (project prompt, section 6).

The signal and every feature at time t must be unchanged when all data
after t is removed, and higher-timeframe features may only use fully
completed candles.
"""
import numpy as np
import pandas as pd

from features_v2_mtf_only import build_extended_features_mtf_only
from pipeline_hist import primary_breakout


def _truncate_and_build(raw, t):
    trunc = build_extended_features_mtf_only(raw.loc[raw.index <= t])
    return trunc


def test_all_features_invariant_to_truncation(synthetic_5m):
    full = build_extended_features_mtf_only(synthetic_5m)
    t = full.index[len(full) - 5]
    trunc = _truncate_and_build(synthetic_5m, t)

    assert t in trunc.index
    a, b = full.loc[t], trunc.loc[t]
    diffs = []
    for c in full.columns:
        va, vb = a[c], b[c]
        if pd.isna(va) and pd.isna(vb):
            continue
        if isinstance(va, (str, bool)) or c in ("entry_time", "exit_time"):
            continue
        try:
            if not (abs(va - vb) <= 1e-12 * max(1.0, abs(va))):
                diffs.append((c, va, vb))
        except TypeError:
            continue
    assert diffs == [], f"features changed with future data removed: {diffs[:5]}"


def test_primary_signal_invariant_to_truncation(synthetic_5m):
    full = build_extended_features_mtf_only(synthetic_5m)
    t = full.index[len(full) - 5]
    trunc = _truncate_and_build(synthetic_5m, t)
    assert primary_breakout(full).loc[t] == primary_breakout(trunc).loc[t]


def test_htf_features_use_completed_candles_only(synthetic_5m):
    """tf240_ret_1 at t must equal the log-return of the last 4h candle
    that fully closed before t — never a partially formed candle."""
    full = build_extended_features_mtf_only(synthetic_5m)
    t = full.index[len(full) - 5]

    htf = (
        synthetic_5m.resample("240min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    completed = htf.index[htf.index <= t - pd.Timedelta(minutes=240)]
    assert len(completed) >= 2

    expected = np.log(htf["close"].loc[completed[-1]]) - np.log(
        htf["close"].loc[completed[-2]]
    )
    assert abs(full.loc[t, "tf240_ret_1"] - expected) < 1e-12
