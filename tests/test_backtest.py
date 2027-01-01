"""Tests for the unified trade extraction, profit factor, and the
max_concurrent position cap (src/backtest.py).

Phase 0 verified the shipped code: the PF epsilon sat OUTSIDE the
division (inf + RuntimeWarning when no losses), and max_concurrent > 1
was not enforced at all.
"""
import numpy as np
import pandas as pd

from backtest import backtest_meta, extract_trades, profit_factor


def _signals(n=4, step_minutes=5, hold_hours=2):
    base = pd.Timestamp("2026-03-02 00:00", tz="UTC")
    rows = []
    for k in range(n):
        t0 = base + pd.Timedelta(minutes=step_minutes * k)
        rows.append({
            "timestamp": t0,
            "meta_p": 0.9,
            "primary_direction": 1,
            "label": 1,
            "entry_price": 1.0700,
            "exit_price": 1.0720,
            "entry_time": t0,
            "exit_time": t0 + pd.Timedelta(hours=hold_hours),
            "ambiguous": False,
        })
    return pd.DataFrame(rows).set_index("timestamp")


# ── profit factor ──────────────────────────────────────────────────

def test_pf_zero_losses_is_inf():
    assert profit_factor([0.001, 0.002]) == float("inf")


def test_pf_mixed_returns_ratio():
    assert abs(profit_factor([0.002, -0.001, 0.001]) - 3.0) < 1e-12


def test_pf_all_losses_is_zero():
    assert profit_factor([-0.001, -0.002]) == 0.0


def test_pf_empty_is_nan():
    assert np.isnan(profit_factor([]))


# ── position cap ───────────────────────────────────────────────────

def test_max_concurrent_1_is_sequential():
    r = backtest_meta(_signals(), threshold=0.5, max_concurrent=1)
    assert r["n_trades"] == 1


def test_max_concurrent_2_caps_overlapping_trades():
    """4 signals, each held 2h, entering 5 minutes apart: with a cap of 2
    the first two open, the rest must be skipped while both are open."""
    r = backtest_meta(_signals(), threshold=0.5, max_concurrent=2)
    assert r["n_trades"] == 2


def test_max_concurrent_0_means_unlimited():
    r = backtest_meta(_signals(), threshold=0.5, max_concurrent=0)
    assert r["n_trades"] == 4


def test_sequential_reopens_after_exit():
    """Hold 5 minutes, enter 5 minutes apart: trades 1 and 2 do not
    overlap (exit strictly before next entry) so both are taken."""
    r = backtest_meta(_signals(n=2, hold_hours=0), threshold=0.5,
                      max_concurrent=1)
    # hold_hours=0 -> exit at entry time; next entry is strictly later
    assert r["n_trades"] == 2


def test_tie_exit_equals_next_entry_is_skipped():
    """exit_time == next entry_time: intrabar ordering is unknowable from
    OHLC, so the original conservative convention skips the second trade
    (23 such ties exist in the real dev OOF at thr=0.55 — verified when
    the unified extractor first ran and the trade count jumped 372→395)."""
    s = _signals(n=2, step_minutes=5, hold_hours=0)
    # trade 1: entry 00:00, exit 00:00; trade 2: entry 00:05 — no tie.
    # Rebuild so trade 1's exit IS trade 2's entry:
    s.loc[s.index[0], "exit_time"] = s["entry_time"].iloc[1]
    r = backtest_meta(s, threshold=0.5, max_concurrent=1)
    assert r["n_trades"] == 1


# ── extraction semantics ───────────────────────────────────────────

def test_cost_subtracted_from_long():
    t = extract_trades(_signals(1), threshold=0.5, cost_bps=1.5)
    expected_gross = 0.002 / 1.0700
    assert abs(t["gross_ret"].iloc[0] - expected_gross) < 1e-12
    assert abs(t["net_ret"].iloc[0] - (expected_gross - 0.00015)) < 1e-12


def test_short_direction_uses_inverted_return():
    s = _signals(1)
    s["primary_direction"] = -1
    s["exit_price"] = 1.0680
    t = extract_trades(s, threshold=0.5, cost_bps=1.5)
    assert t["gross_ret"].iloc[0] > 0


def test_ambiguous_rows_are_excluded():
    s = _signals(2)
    s.loc[s.index[0], "ambiguous"] = True
    t = extract_trades(s, threshold=0.5, cost_bps=1.5)
    assert len(t) == 1


def test_threshold_filters_meta_p():
    s = _signals(2)
    s.loc[s.index[1], "meta_p"] = 0.3
    t = extract_trades(s, threshold=0.5, cost_bps=1.5)
    assert len(t) == 1


def test_missing_meta_p_column_raises():
    s = _signals(1).drop(columns=["meta_p"])
    try:
        extract_trades(s, threshold=0.5, cost_bps=1.5)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_empty_result_has_stable_schema():
    s = _signals(1)
    s["meta_p"] = 0.1
    t = extract_trades(s, threshold=0.5, cost_bps=1.5)
    assert len(t) == 0
    assert list(t.columns) == ["entry_time", "exit_time", "direction",
                               "meta_p", "label", "gross_ret", "net_ret"]
