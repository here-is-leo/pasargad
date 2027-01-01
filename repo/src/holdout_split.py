"""تقسیم داده به development و final holdout."""
import pandas as pd
from pathlib import Path

CUTOFF = "2026-06-01"  # ۶ ماه آخر holdout

def split_and_save():
    path = Path("data/raw_hist/eurusd_5m_hist.parquet")
    df = pd.read_parquet(path)
    cutoff = pd.Timestamp(CUTOFF, tz="UTC")
    dev = df[df.index < cutoff]
    hold = df[df.index >= cutoff]
    print(f"dev:    {len(dev):,}  {dev.index.min()} -> {dev.index.max()}")
    print(f"holdout: {len(hold):,}  {hold.index.min()} -> {hold.index.max()}")
    dev.to_parquet("data/raw_hist/eurusd_5m_dev.parquet")
    hold.to_parquet("data/raw_hist/eurusd_5m_holdout.parquet")


if __name__ == "__main__":
    split_and_save()