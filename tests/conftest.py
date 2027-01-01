"""Shared test configuration.

Import order matters: ``server/`` is placed before ``src/`` on sys.path so
name resolution for modules that exist in both trees is deterministic while
the Phase-1 unification lands. ``data/`` artifacts are never touched by the
test suite; all market-like frames are synthetic and used only to verify
code behavior, never reported as market results.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "server"))

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def synthetic_5m(rng):
    """Synthetic EURUSD-like 5-minute OHLC (code-behavior tests only)."""
    n = 3000
    idx = pd.date_range("2026-01-05 00:00", periods=n, freq="5min", tz="UTC")
    close = 1.0700 + np.cumsum(rng.normal(0, 0.0004, n))
    open_ = close + rng.normal(0, 0.0002, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.0003, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.0003, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}, index=idx
    )
