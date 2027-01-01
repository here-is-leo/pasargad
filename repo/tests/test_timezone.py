"""Tests for the single idempotent HistData EST -> UTC conversion.

HistData ASCII files are stamped in fixed EST (UTC-5, no DST). The old
ingest code parsed them as if they were already UTC, leaving every
2024-2026 parquet 5 hours behind true UTC, and three ad-hoc fix scripts
applied (and once double-applied) shifts on saved files.
"""
import pandas as pd

from histdata_time import parse_histdata_timestamps


def test_winter_stamp_converts_est_to_utc():
    idx = parse_histdata_timestamps(pd.Series(["20240102 120000"]))
    assert idx[0] == pd.Timestamp("2024-01-02 17:00:00", tz="UTC")


def test_summer_stamp_keeps_fixed_offset_no_dst():
    """Fixed EST means July is also UTC-5 (America/New_York would be UTC-4)."""
    idx = parse_histdata_timestamps(pd.Series(["20240715 120000"]))
    assert idx[0] == pd.Timestamp("2024-07-15 17:00:00", tz="UTC")


def test_output_is_utc_aware_and_ordered():
    idx = parse_histdata_timestamps(
        pd.Series(["20240102 120000", "20240102 120100"])
    )
    assert str(idx.dtype) == "datetime64[ns, UTC]"
    assert idx.is_monotonic_increasing


def test_parsing_is_pure_and_idempotent():
    s = pd.Series(["20240102 170000", "20240102 170100"])
    assert parse_histdata_timestamps(s).equals(parse_histdata_timestamps(s))


def test_us_dst_transition_day_is_not_ambiguous():
    """2025-03-09 02:00 does not exist in America/New_York (spring forward);
    fixed EST has no transitions, so it must parse without error."""
    idx = parse_histdata_timestamps(
        pd.Series(["20250309 020000", "20250309 030000"])
    )
    assert idx[1] - idx[0] == pd.Timedelta(hours=1)


def test_ingest_helpers_no_longer_exist():
    """The ad-hoc shift-on-saved-parquet scripts must stay deleted."""
    import subprocess
    status = subprocess.run(
        ["git", "ls-files", "src/"],
        capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).parent.parent),
    ).stdout
    for gone in ("fix_timezone.py", "fix_timezone_once.py", "set_utc_safe.py"):
        assert gone not in status
