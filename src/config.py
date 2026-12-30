"""Central configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data/raw"
DATA_PROCESSED = PROJECT_ROOT / "data/processed"
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

EURUSD_FILE = DATA_RAW / "eurusd_5m.parquet"

# Labeling
LABEL_HORIZON = 18
LABEL_TP = 2.0
LABEL_SL = 2.0

# Model
N_FOLDS = 5
EMBARGO = 60
MIN_TRAIN_FRAC = 0.4

# Backtest (realistic retail ECN)
SPREAD_BPS = 1.0
SLIPPAGE_BPS = 0.5

# Calendar
US_HOLIDAYS_2026 = [
    "2026-01-01",
    "2026-07-04",
    "2026-11-26",  # Thanksgiving
    "2026-12-25",
]
HOLIDAY_WINDOW_DAYS = 2