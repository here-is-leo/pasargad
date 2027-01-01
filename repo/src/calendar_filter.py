"""حذف روزهای تعطیل و رویدادهای تقویمی."""
import pandas as pd
import config


def build_holiday_dates():
    dates = []
    for d in config.US_HOLIDAYS_2026:
        ts = pd.Timestamp(d, tz="UTC")
        for offset in range(-config.HOLIDAY_WINDOW_DAYS,
                            config.HOLIDAY_WINDOW_DAYS + 1):
            dates.append(ts + pd.Timedelta(days=offset))
    return dates


def filter_holidays(df, window_days=2):
    holidays = build_holiday_dates()
    mask = pd.Series(False, index=df.index)
    for h in holidays:
        mask |= (df.index.date == h.date())
    return df[~mask]


def filter_nfp(df):
    """NFP = جمعه اول هر ماه."""
    nfp = (df.index.day <= 7) & (df.index.dayofweek == 4)
    return df[~nfp]


def filter_calendar(df, exclude_holidays=True, exclude_nfp=False):
    df = df.copy()
    n0 = len(df)
    if exclude_holidays:
        df = filter_holidays(df)
    if exclude_nfp:
        df = filter_nfp(df)
    print(f"calendar filter: {n0:,} -> {len(df):,} ({n0-len(df):,} removed)")
    return df