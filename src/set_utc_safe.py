"""تنظیم timezone به UTC — به‌صورت ایمن و idempotent."""
import pandas as pd
from pathlib import Path

RAW_HIST = Path("data/raw_hist")

for name in ["eurusd_5m_hist.parquet", "eurusd_15m_hist.parquet"]:
    path = RAW_HIST / name
    if not path.exists():
        continue
    df = pd.read_parquet(path)
    start = df.index.min()
    # HistData EST (UTC-5): 2024-01-01 17:00 = 22:00 UTC
    if start.hour == 17:
        df.index = df.index + pd.Timedelta(hours=5)
        df.to_parquet(path)
        print(f"{name}: +5h → {df.index.min()} -> {df.index.max()}")
    elif start.hour == 22:
        print(f"{name}: already UTC (start 22:00), no change")
    else:
        print(f"{name}: WARNING unexpected start hour {start.hour} — manual check needed")