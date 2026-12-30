"""برگرداندن ۵ ساعت — چون fix_timezone دو بار اجرا شده."""
import pandas as pd
from pathlib import Path

RAW_HIST = Path("data/raw_hist")

for name in ["eurusd_5m_hist.parquet", "eurusd_15m_hist.parquet"]:
    path = RAW_HIST / name
    if not path.exists():
        continue
    df = pd.read_parquet(path)
    print(f"{name} before: {df.index.min()} -> {df.index.max()}")
    df.index = df.index - pd.Timedelta(hours=5)   # ← برگرداندن به UTC
    df.to_parquet(path)
    print(f"{name} after:  {df.index.min()} -> {df.index.max()}")