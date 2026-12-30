"""Backtest meta-labeling signals — sequential, cost-aware."""
import numpy as np
import pandas as pd


def backtest_meta(oof, threshold=0.55, spread_bps=1.0, slippage_bps=0.5,
                  max_concurrent=1):
    """شامل TP, SL, timeout — همه‌ی سیگنال‌ها با meta_p."""
    df = oof.sort_index().copy()
    df = df[df["meta_p"].notna()].copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True)
    df = df[df["entry_time"].notna() & df["exit_time"].notna()]
    df = df[~df["ambiguous"].fillna(False).astype(bool)]

    cost = (spread_bps + slippage_bps) / 10000.0
    signals = df[df["meta_p"] >= threshold].sort_values("entry_time")

    trades = []
    occupied_until = pd.Timestamp("1970-01-01", tz="UTC")

    for ts, row in signals.iterrows():
        if max_concurrent == 1 and row["entry_time"] <= occupied_until:
            continue
        direction = int(row["primary_direction"])
        entry = row["entry_price"]
        exit_ = row["exit_price"]
        gross = (exit_ - entry) / entry if direction == 1 \
            else (entry - exit_) / entry
        net = gross - cost
        trades.append({
            "entry_time": row["entry_time"],
            "exit_time": row["exit_time"],
            "direction": direction,
            "meta_p": float(row["meta_p"]),
            "label": int(row["label"]) if pd.notna(row["label"]) else None,
            "gross_ret": float(gross),
            "net_ret": float(net),
        })
        occupied_until = max(occupied_until, row["exit_time"])

    if not trades:
        return {"threshold": threshold, "n_trades": 0, "win_rate": np.nan,
                "gross_avg": np.nan, "net_avg": np.nan, "total_ret": np.nan,
                "profit_factor": np.nan}

    t = pd.DataFrame(trades).sort_values("exit_time").reset_index(drop=True)
    equity = (1 + t["net_ret"]).cumprod()
    wins = t["net_ret"] > 0
    pf = (t.loc[wins, "net_ret"].sum() /
          abs(t.loc[~wins, "net_ret"].sum()) + 1e-9)
    sharpe = t["net_ret"].mean() / (t["net_ret"].std() + 1e-9) * np.sqrt(len(t))
    max_dd = (equity / equity.cummax() - 1).min()

    n_timeout = (t["label"] == -1).sum()
    return {
        "threshold": threshold,
        "n_trades": len(t),
        "n_timeout": int(n_timeout),
        "win_rate": float(wins.mean()),
        "gross_avg": float(t["gross_ret"].mean()),
        "net_avg": float(t["net_ret"].mean()),
        "total_ret": float(equity.iloc[-1] - 1),
        "profit_factor": float(pf),
        "sharpe_like": float(sharpe),
        "max_drawdown": float(max_dd),
    }

def sweep_thresholds(oof, thresholds=(0.50, 0.55, 0.60, 0.65, 0.70)):
    return pd.DataFrame([backtest_meta(oof, threshold=t) for t in thresholds])