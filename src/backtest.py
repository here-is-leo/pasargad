"""Backtest meta-labeling signals — sequential, cost-aware.

Single canonical trade-extraction and profit-factor implementation.
Phase 0 found the epsilon OUTSIDE the PF division (returning inf plus a
RuntimeWarning), a position cap that was only enforced for
max_concurrent == 1, and five diverged copies of this logic across the
holdout/diagnostic scripts (some capping PF at 999).
"""
import numpy as np
import pandas as pd


def profit_factor(net_returns) -> float:
    """Gross wins / gross losses.

    inf when there are no losing trades (a fact to report, not to hide
    behind a 999 cap); 0.0 when everything lost; NaN for no trades.
    """
    net = np.asarray(net_returns, dtype=float)
    if net.size == 0:
        return float("nan")
    wins = net[net > 0].sum()
    losses = abs(net[net <= 0].sum())
    if losses == 0:
        return float("inf") if wins > 0 else 0.0
    return float(wins / losses)


def extract_trades(signals: pd.DataFrame, threshold: float,
                   cost_bps: float, max_concurrent: int = 1) -> pd.DataFrame:
    """Extract a sequential trade list from meta-labeled signal rows.

    Entry/exit prices and times come from the labeling step. A candidate
    is skipped while `max_concurrent` or more already-accepted trades are
    still open (exit_time strictly after the candidate's entry_time);
    max_concurrent=0 means unlimited. Rows with missing entry/exit or an
    ambiguous outcome are excluded.
    """
    df = signals.copy()
    if "meta_p" not in df.columns:
        raise ValueError("extract_trades requires a meta_p column")
    df = df[df["meta_p"].notna()]
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True)
    df = df[df["entry_time"].notna() & df["exit_time"].notna()]
    df = df[~df["ambiguous"].fillna(False).astype(bool)]
    df = df[df["meta_p"] >= threshold].sort_values("entry_time")

    cost = cost_bps / 10000.0
    trades = []
    open_exits: list = []
    for _, row in df.iterrows():
        if max_concurrent >= 1:
            # A position whose exit_time EQUALS the candidate's entry_time
            # still counts as open: intrabar ordering is unknowable from
            # OHLC, so the original sequential backtest's conservative
            # convention (skip on ties) is preserved.
            active = sum(1 for t in open_exits if t >= row["entry_time"])
            if active >= max_concurrent:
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
        open_exits.append(row["exit_time"])

    if not trades:
        return pd.DataFrame(
            columns=["entry_time", "exit_time", "direction", "meta_p",
                     "label", "gross_ret", "net_ret"]
        )
    return pd.DataFrame(trades).sort_values("exit_time").reset_index(drop=True)


def backtest_meta(oof, threshold=0.55, spread_bps=1.0, slippage_bps=0.5,
                  max_concurrent=1):
    """شامل TP, SL, timeout — همه‌ی سیگنال‌ها با meta_p >= threshold."""
    t = extract_trades(oof, threshold=threshold,
                       cost_bps=spread_bps + slippage_bps,
                       max_concurrent=max_concurrent)

    if len(t) == 0:
        return {"threshold": threshold, "n_trades": 0, "n_timeout": 0,
                "win_rate": np.nan, "gross_avg": np.nan, "net_avg": np.nan,
                "total_ret": np.nan, "profit_factor": np.nan,
                "sharpe_like": np.nan, "max_drawdown": np.nan}

    equity = (1 + t["net_ret"]).cumprod()
    wins = t["net_ret"] > 0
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
        "profit_factor": profit_factor(t["net_ret"]),
        "sharpe_like": float(sharpe),
        "max_drawdown": float(max_dd),
    }


def sweep_thresholds(oof, thresholds=(0.50, 0.55, 0.60, 0.65, 0.70)):
    return pd.DataFrame([backtest_meta(oof, threshold=t) for t in thresholds])
