"""دانلود جفت‌ارزها و شاخص‌های مرتبط برای cross-asset features."""
import pandas as pd
import yfinance as yf
from pathlib import Path

RAW_DIR = Path("data/raw")

SYMBOLS = {
    "gbpusd": "GBPUSD=X",
    "usdjpy": "USDJPY=X",
    "eurgbp": "EURGBP=X",
    "dxy":    "DX-Y.NYB",
}


def clean(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume",
    })
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "timestamp"
    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[cols]
    df = df.dropna(how="all", subset=["open", "high", "low", "close"])
    df = df[~df.index.duplicated(keep="first")]
    df = df[df["high"] > df["low"]]
    return df.sort_index()


def download_one(ticker, interval="5m", period="60d"):
    df = yf.download(ticker, interval=interval, period=period,
                     progress=False, auto_adjust=False, repair=False)
    if df is None or len(df) == 0:
        return pd.DataFrame()
    return clean(df)


if __name__ == "__main__":
    for name, ticker in SYMBOLS.items():
        for interval in ["5m", "15m"]:
            path = RAW_DIR / f"{name}_{interval}.parquet"
            if path.exists():
                print(f"skip {path.name}")
                continue
            df = download_one(ticker, interval=interval)
            if len(df) == 0:
                print(f"WARN: {name} {interval} empty")
                continue
            df.to_parquet(path)
            print(f"saved {len(df):,} rows -> {path.name}")