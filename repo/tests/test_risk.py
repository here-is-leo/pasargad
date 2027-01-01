"""Tests for the unified risk module (src/risk.py)."""
from risk import calculate_position, max_concurrent_positions


def test_lot_size_rounds_down_never_exceeds_risk_budget():
    """0.16667 exact lots must floor to 0.16, not round to 0.17.

    Phase 0 measured round() overshooting the stated risk: 0.17 lots on
    a 6-pip stop = $10.20 risk on a $10 budget.
    """
    pos = calculate_position(1000, 1.0, 1.0700, 1.06940, 1.07120)
    assert pos["lot_size"] == 0.16
    assert pos["lot_size_exact"] == 0.166667
    implied_risk = pos["lot_size"] * pos["sl_pips"] * pos["pip_value_per_lot"]
    assert implied_risk <= 10.0
    assert pos["rr_ratio"] == 2.0  # tp 12 pips / sl 6 pips
    assert "warning" not in pos


def test_zero_lot_after_rounding_is_flagged():
    """A $0.10 risk budget on a 6-pip stop floors to 0 lots."""
    pos = calculate_position(10, 1.0, 1.0700, 1.06940, 1.07120)
    assert pos["lot_size"] == 0.0
    assert "warning" in pos


def test_zero_sl_distance_is_rejected():
    assert "error" in calculate_position(1000, 1.0, 1.0700, 1.0700, 1.0800)


def test_usdjpy_notional_is_direct_usd():
    pos = calculate_position(1000, 1.0, 150.00, 149.50, 151.00, pair="USDJPY")
    assert pos["notional_usd"] == round(pos["lot_size"] * 100_000, 2)


def test_eurusd_notional_uses_quote():
    pos = calculate_position(1000, 1.0, 1.0700, 1.0690, 1.0720)
    assert pos["notional_usd"] == round(pos["lot_size"] * 100_000 * 1.0700, 2)
    assert pos["margin_usd"] == round(pos["notional_usd"] / 100, 2)


def test_max_concurrent_positions_zero_risk_guard():
    mc = max_concurrent_positions(1000, 0.0)
    assert mc["max_by_risk"] == 999
    assert mc["max_by_margin"] == 100
    assert mc["recommended"] == 100


def test_max_concurrent_positions_by_risk():
    mc = max_concurrent_positions(1000, 1.0, max_total_risk_percent=5.0,
                                  margin_per_position_usd=10.7)
    assert mc["max_by_risk"] == 5
    assert mc["recommended"] == 5
