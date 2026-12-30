"""اصلاح timezone: HistData EST (UTC-5) → UTC"""
import pandas as pd
from pathlib import Path

RAW_HIST = Path("data/raw_hist")

for name in ["eurusd_5m_hist.parquet", "eurusd_15m_hist.parquet"]:
    path = RAW_HIST / name
    if not path.exists():
        print(f"skip {name}: not found")
        continue
    df = pd.read_parquet(path)
    print(f"{name}: {len(df):,} rows, {df.index.min()} -> {df.index.max()}")

    # HistData = EST (UTC-5, no DST) → add 5 hours to get UTC
    df.index = df.index + pd.Timedelta(hours=5)
    df.to_parquet(path)
    print(f"  after:    {df.index.min()} -> {df.index.max()}")
    print(f"  saved -> {path}")