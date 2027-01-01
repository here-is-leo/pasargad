"""دانلود و بارگذاری دیتای فارکس."""
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta, timezone

RAW_DIR = Path("data/raw")


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """پاکسازی: حذف MultiIndex، نام ستون‌ها، نرمال‌سازی timezone، حذف کندل‌های flat."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })
    # نرمال‌سازی همه به UTC (رفع مشکل DST)
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"
    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[cols]
    df = df.dropna(how="all", subset=["open", "high", "low", "close"])
    df = df[~df.index.duplicated(keep="first")]
    # حذف کندل‌های flat (بازار تعطیل) — high==low یعنی هیچ حرکتی نبوده
    before = len(df)
    df = df[df["high"] > df["low"]]
    removed = before - len(df)
    if removed > 0:
        print(f"removed {removed:,} flat candles (market closed)")
    return df.sort_index()

def _download_single(symbol, interval, period):
    return yf.download(symbol, interval=interval, period=period,
                       progress=False, auto_adjust=False, repair=False)


def _download_chunked(symbol, interval, period, chunk_days=15):
    """دانلود تکه‌تکه برای دوره‌های طولانی که yfinance گاهی خالی برمی‌گرداند."""
    days = int(period.rstrip("d")) if period.endswith("d") else 60
    dfs = []
    end = datetime.now(timezone.utc)
    remaining = days
    while remaining > 0:
        chunk = min(chunk_days, remaining)
        start = end - timedelta(days=chunk)
        df = yf.download(symbol, interval=interval,
                         start=start.strftime("%Y-%m-%d"),
                         end=end.strftime("%Y-%m-%d"),
                         progress=False, auto_adjust=False, repair=False)
        if df is not None and len(df) > 0:
            dfs.append(df)
        end = start
        remaining -= chunk
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs)


def download_yfinance(symbol="EURUSD=X", interval="5m", period="60d"):
    df = _download_single(symbol, interval, period)
    if df is None or len(df) == 0:
        print(f"single request empty for {interval}/{period}; trying chunked")
        df = _download_chunked(symbol, interval, period)
    if df is None or len(df) == 0:
        return pd.DataFrame()
    return _clean(df)


def save_parquet(df, name):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.parquet"
    df.to_parquet(path)
    print(f"saved {len(df):,} rows -> {path}")


if __name__ == "__main__":
    for interval in ["5m", "15m"]:
        df = download_yfinance("EURUSD=X", interval=interval, period="60d")
        if len(df) == 0:
            print(f"WARNING: {interval} empty!")
            continue
        save_parquet(df, f"eurusd_{interval}")
        print(df.tail(3))