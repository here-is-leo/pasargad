"""Triple-barrier با execution واقعی: entry در open کندل بعدی، حذف ambiguous."""
import numpy as np
import pandas as pd


def triple_barrier_next_bar(df: pd.DataFrame,
                             horizon: int = 12,
                             tp_mult: float = 1.0,
                             sl_mult: float = 1.0,
                             atr_col: str = "atr_14") -> pd.DataFrame:
    """
    Signal on candle i (features use close[i]).
    Entry at open[i+1].
    TP = entry + tp_mult * ATR[i]
    SL = entry - sl_mult * ATR[i]
    Scan candles i+1 .. i+horizon (inclusive) for first hit.

    Output aligned with df index:
      label: 1 (TP), 0 (SL), -1 (timeout), NaN (ambiguous — exclude)
      entry_price, exit_price, entry_time, exit_time
      exit_idx, elapsed_minutes
      ambiguous, gap_through_stop, gap_through_tp
    """
    n = len(df)
    high = df["high"].values
    low = df["low"].values
    open_ = df["open"].values
    close = df["close"].values
    atr = df[atr_col].values
    idx = df.index

    label = np.full(n, np.nan)
    entry_price = np.full(n, np.nan)
    exit_price = np.full(n, np.nan)
    exit_idx = np.full(n, -1, dtype=int)
    entry_time = [None] * n
    exit_time = [None] * n
    elapsed_min = np.full(n, np.nan)
    ambiguous = np.zeros(n, dtype=bool)
    gap_stop = np.zeros(n, dtype=bool)
    gap_tp = np.zeros(n, dtype=bool)

    for i in range(n - horizon - 1):
        e_idx = i + 1
        entry = open_[e_idx]
        if np.isnan(entry) or np.isnan(atr[i]):
            continue
        entry_price[i] = entry
        entry_time[i] = idx[e_idx]

        tp = entry + tp_mult * atr[i]
        sl = entry - sl_mult * atr[i]

        hit = None
        j_end = min(i + horizon, n - 1)
        for j in range(e_idx, j_end + 1):
            hit_tp = high[j] >= tp
            hit_sl = low[j] <= sl

            if hit_tp and hit_sl:
                hit = "ambiguous"
                exit_idx[i] = j
                exit_time[i] = idx[j]
                break
            if hit_sl:
                hit = "sl"
                exit_idx[i] = j
                if open_[j] < sl:
                    exit_price[i] = open_[j]
                    gap_stop[i] = True
                else:
                    exit_price[i] = sl
                exit_time[i] = idx[j]
                break
            if hit_tp:
                hit = "tp"
                exit_idx[i] = j
                if open_[j] > tp:
                    exit_price[i] = open_[j]
                    gap_tp[i] = True
                else:
                    exit_price[i] = tp
                exit_time[i] = idx[j]
                break

        if hit is None:
            hit = "timeout"
            j = j_end
            exit_idx[i] = j
            exit_price[i] = close[j]
            exit_time[i] = idx[j]

        if hit == "ambiguous":
            ambiguous[i] = True
            label[i] = np.nan
        elif hit == "tp":
            label[i] = 1
        elif hit == "sl":
            label[i] = 0
        else:
            label[i] = -1

        elapsed_min[i] = (idx[exit_idx[i]] - idx[e_idx]).total_seconds() / 60

    entry_time_dt = pd.to_datetime(entry_time, utc=True)
    exit_time_dt = pd.to_datetime(exit_time, utc=True)

    return pd.DataFrame({
        "label": label,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "exit_idx": exit_idx,
        "entry_time": entry_time_dt,
        "exit_time": exit_time_dt,
        "elapsed_minutes": elapsed_min,
        "ambiguous": ambiguous,
        "gap_through_stop": gap_stop,
        "gap_through_tp": gap_tp,
    }, index=df.index)


def attach_labels(features_df: pd.DataFrame, labels_df: pd.DataFrame) -> pd.DataFrame:
    """ستون‌های برچسب را به دیتافریم فیچرها اضافه می‌کند — بدون .values تا tz حفظ شود."""
    out = features_df.copy()
    for col in labels_df.columns:
        out[col] = labels_df[col]
    return out


if __name__ == "__main__":
    from pathlib import Path
    from features import build_features

    RAW_DIR = Path("data/raw")
    df = pd.read_parquet(RAW_DIR / "eurusd_5m.parquet")
    df = build_features(df)

    labels = triple_barrier_next_bar(df, horizon=12, tp_mult=1.0, sl_mult=1.0)
    df = attach_labels(df, labels)

    total = len(df)
    dropped_nan = df["label"].isna().sum()
    df_clean = df[df["label"].isin([0, 1, -1])]

    print(f"total rows:              {total:,}")
    print(f"ambiguous (NaN label):   {dropped_nan:,} ({dropped_nan/total:.2%})")
    print(f"gap_through_stop:        {df['gap_through_stop'].sum():,}")
    print(f"gap_through_tp:          {df['gap_through_tp'].sum():,}")
    print(f"\nclass distribution (valid rows):")
    print(df_clean["label"].value_counts(normalize=True).sort_index())
    print(f"\nmedian elapsed_minutes by label:")
    print(df_clean.groupby("label")["elapsed_minutes"].median())

    print(f"\nentry_time dtype: {df['entry_time'].dtype}")
    print(f"exit_time dtype:  {df['exit_time'].dtype}")