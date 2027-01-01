"""Characterization tests for triple-barrier labeling (src/labeling.py).

These encode the behaviors verified during Phase 0 inspection:
entry at next bar open, barriers from the signal bar's ATR, window
invariance, same-bar ambiguity, and gap handling.
"""
import numpy as np
import pandas as pd

from labeling import triple_barrier_next_bar
from features import build_features

H, TP, SL = 18, 2.0, 2.0


def _hand_frame():
    """Deterministic frame: one bar (index 49) straddles both barriers.

    With atr_14 = 0.0010 the long barriers for a signal at bar 48 are
    TP = entry + 0.0020 and SL = entry - 0.0020.
    """
    idx = pd.date_range("2026-01-05", periods=60, freq="5min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": np.full(60, 1.0700),
            "high": np.concatenate([np.full(49, 1.0701), [1.0800], np.full(10, 1.0701)]),
            "low": np.concatenate([np.full(49, 1.0699), [1.0600], np.full(10, 1.0699)]),
            "close": np.full(60, 1.0700),
        },
        index=idx,
    )
    df["atr_14"] = 0.0010
    return df


def test_entry_is_next_bar_open(synthetic_5m):
    df = build_features(synthetic_5m)
    lab = triple_barrier_next_bar(df, horizon=H, tp_mult=TP, sl_mult=SL)
    i = 200
    assert abs(lab.iloc[i]["entry_price"] - df["open"].iloc[i + 1]) < 1e-12


def test_barrier_levels_use_signal_bar_atr(synthetic_5m):
    df = build_features(synthetic_5m)
    lab = triple_barrier_next_bar(df, horizon=H, tp_mult=TP, sl_mult=SL)

    tp_hit = ((lab["label"] == 1) & ~lab["gap_through_tp"]).values
    sl_hit = ((lab["label"] == 0) & ~lab["gap_through_stop"]).values
    assert tp_hit[200:1000].any() and sl_hit[200:1000].any()

    i = 200 + int(np.argmax(tp_hit[200:1000]))
    expected_tp = lab["entry_price"].iloc[i] + TP * df["atr_14"].iloc[i]
    assert abs(lab["exit_price"].iloc[i] - expected_tp) < 1e-9

    j = 200 + int(np.argmax(sl_hit[200:1000]))
    expected_sl = lab["entry_price"].iloc[j] - SL * df["atr_14"].iloc[j]
    assert abs(lab["exit_price"].iloc[j] - expected_sl) < 1e-9


def test_label_invariant_to_truncation(synthetic_5m):
    """Mandatory leak test: label[i] must not depend on data after i+horizon."""
    df = build_features(synthetic_5m)
    lab_full = triple_barrier_next_bar(df, horizon=H, tp_mult=TP, sl_mult=SL)
    i = 200
    # the labeling loop covers range(n - horizon - 1): keep the 1-row slack
    lab_trunc = triple_barrier_next_bar(
        df.iloc[: i + H + 2], horizon=H, tp_mult=TP, sl_mult=SL
    )
    assert lab_full.iloc[i]["label"] == lab_trunc.iloc[i]["label"]
    assert abs(lab_full.iloc[i]["exit_price"] - lab_trunc.iloc[i]["exit_price"]) < 1e-12


def test_same_bar_tp_and_sl_is_ambiguous():
    lab = triple_barrier_next_bar(_hand_frame(), horizon=10, tp_mult=2.0, sl_mult=2.0)
    row = lab.iloc[48]
    assert bool(row["ambiguous"])
    assert pd.isna(row["label"])


def test_gap_through_stop_exits_at_open():
    gap = _hand_frame()
    # signal at bar 47, entry open[48]=1.0700; bar 49 opens below SL=1.0680
    gap.iloc[49] = {
        "open": 1.0650, "high": 1.0660, "low": 1.0640, "close": 1.0655,
        "atr_14": 0.0010,
    }
    lab = triple_barrier_next_bar(gap, horizon=10, tp_mult=2.0, sl_mult=2.0)
    row = lab.iloc[47]
    assert row["label"] == 0
    assert abs(row["exit_price"] - 1.0650) < 1e-12
    assert bool(row["gap_through_stop"])
