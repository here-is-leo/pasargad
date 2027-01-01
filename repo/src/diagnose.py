# src/diagnose.py
"""تشخیص سلامت دیتا برای 5m و 15m."""
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")


def diagnose(symbol="eurusd"):
    for tf in ["5m", "15m"]:
        path = RAW_DIR / f"{symbol}_{tf}.parquet"
        df = pd.read_parquet(path)
        print(f"\n=== {symbol} {tf} ===")
        print(f"rows: {len(df):,}")
        print(f"days: {df.index.normalize().nunique()}")
        print(f"first: {df.index.min()} | last: {df.index.max()}")
        diffs = df.index.to_series().diff().dt.total_seconds()
        tf_sec = 300 if tf == "5m" else 900
        print(f"gaps > 1h: {(diffs > 3600).sum()}")
        print(f"gaps > 6x interval: {(diffs > tf_sec * 6).sum()}")


if __name__ == "__main__":
    diagnose()