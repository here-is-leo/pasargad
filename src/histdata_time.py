"""Timezone conversion for HistData ASCII 1-minute files.

HistData stamps its ASCII M1 files in fixed EST (UTC-5) with NO
daylight-saving transitions. Phase 0 verified this empirically against
yfinance on a 2,262-bar overlap: shifting by +5h drops the mean close
difference from 17.9 to 3.3 pips, and the remaining offset is the
HistData-bid vs Yahoo-mid feed difference.

Convert exactly once, at ingest, to UTC. No other step in the pipeline
may shift timestamps. (The former fix_timezone.py / fix_timezone_once.py
/ set_utc_safe.py scripts applied ad-hoc shifts on saved parquets and
caused a documented double-shift incident; they have been removed.)
"""
import pandas as pd

# POSIX sign inversion: Etc/GMT+5 is fixed UTC-5 (no DST).
HISTDATA_TZ = "Etc/GMT+5"


def parse_histdata_timestamps(values) -> pd.DatetimeIndex:
    """Parse raw 'YYYYMMDD HHMMSS' EST stamps into a tz-aware UTC index."""
    dt = pd.to_datetime(values, format="%Y%m%d %H%M%S")
    if isinstance(dt, pd.Series):
        dt = pd.DatetimeIndex(dt)
    return dt.tz_localize(HISTDATA_TZ).tz_convert("UTC")
