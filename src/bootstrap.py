"""Block bootstrap — با تکرار درست بلوک‌های تکراری."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _group_by_date(df, date_col="date"):
    """گروه‌بندی بر اساس روز برای سرعت."""
    return {d: df[df[date_col] == d] for d in df[date_col].unique()}


def block_bootstrap_auc(oof, n_rep=1000, block_days=1, seed=42):
    """
    Block bootstrap روی AUC با بلوک‌های روزانه.
    هر بار که یک روز انتخاب می‌شود، همه‌ی ردیف‌های آن روز کپی می‌شوند.
    """
    rng = np.random.default_rng(seed)
    df = oof[oof["meta_target"].notna()].copy()
    if len(df) < 100:
        return {"error": "too few rows", "n": len(df)}

    df["date"] = df.index.date
    dates = np.array(sorted(df["date"].unique()))
    n_dates = len(dates)
    if n_dates < 10:
        return {"error": "too few dates", "n_dates": n_dates}

    by_date = _group_by_date(df)

    aucs = []
    for _ in range(n_rep):
        chosen = rng.integers(0, n_dates, size=n_dates)
        # concat همه‌ی بلوک‌های انتخاب‌شده (روز تکراری = بلوک تکراری)
        blocks = [by_date[dates[i]] for i in chosen]
        sample = pd.concat(blocks, ignore_index=True)
        if len(sample) < 50 or sample["meta_target"].nunique() < 2:
            continue
        aucs.append(roc_auc_score(sample["meta_target"], sample["meta_p"]))

    if not aucs:
        return {"error": "no valid bootstrap"}

    arr = np.array(aucs)
    return {
        "method": "block_day",
        "auc_mean": float(arr.mean()),
        "auc_median": float(np.median(arr)),
        "ci_low_5": float(np.percentile(arr, 5)),
        "ci_high_95": float(np.percentile(arr, 95)),
        "p_auc_gt_0.5": float((arr > 0.5).mean()),
        "n_rep_ok": len(arr),
        "n_dates": n_dates,
    }


def block_bootstrap_trades(oof, threshold=0.55, n_rep=1000, seed=42,
                            spread_bps=1.0, slippage_bps=0.5,
                            max_concurrent=1):
    """
    Block bootstrap روی PF، win_rate، total_ret.
    از همان منطق backtest_meta برای استخراج trade list استفاده می‌کند.
    """
    # ── استخراج trade list (همان منطق backtest_meta) ──
    df = oof.sort_index().copy()
    df = df[df["meta_p"].notna()].copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True)
    df = df[df["entry_time"].notna() & df["exit_time"].notna()]
    df = df[~df["ambiguous"].fillna(False).astype(bool)]

    cost = (spread_bps + slippage_bps) / 10000.0
    signals = df[df["meta_p"] >= threshold].sort_values("entry_time")

    trades = []
    occupied = pd.Timestamp("1970-01-01", tz="UTC")
    for ts, row in signals.iterrows():
        if max_concurrent == 1 and row["entry_time"] <= occupied:
            continue
        direction = int(row["primary_direction"])
        entry = row["entry_price"]
        exit_ = row["exit_price"]
        if direction == 1:
            gross = (exit_ - entry) / entry
        else:
            gross = (entry - exit_) / entry
        net = gross - cost
        trades.append({
            "date": row["exit_time"].date(),
            "entry_time": row["entry_time"],
            "exit_time": row["exit_time"],
            "direction": direction,
            "label": int(row["label"]) if pd.notna(row["label"]) else None,
            "gross_ret": float(gross),
            "net_ret": float(net),
        })
        occupied = max(occupied, row["exit_time"])

    n = len(trades)
    if n < 20:
        return {"error": "too few trades", "n_trades": n}

    t = pd.DataFrame(trades)
    dates = np.array(sorted(t["date"].unique()))
    n_dates = len(dates)

    if n_dates < 10:
        return {"error": "too few dates", "n_trades": n,
                "n_dates": n_dates}

    by_date = _group_by_date(t)

    # ── bootstrap ──
    rng = np.random.default_rng(seed)
    pfs, rets, wins = [], [], []
    for _ in range(n_rep):
        chosen = rng.integers(0, n_dates, size=n_dates)
        blocks = [by_date[dates[i]] for i in chosen]
        sample = pd.concat(blocks, ignore_index=True)
        if len(sample) < 10:
            continue

        w = sample["net_ret"] > 0
        if w.sum() == 0 or (~w).sum() == 0:
            # اگر همه برنده یا همه بازنده — PF تعریف‌نشده
            continue

        pf = (sample.loc[w, "net_ret"].sum() /
              abs(sample.loc[~w, "net_ret"].sum()) + 1e-9)
        pfs.append(pf)
        rets.append((1 + sample["net_ret"]).prod() - 1)
        wins.append(w.mean())

    if not pfs:
        return {"error": "no valid bootstrap", "n_trades": n,
                "n_dates": n_dates}

    arr_pf = np.array(pfs)
    arr_rets = np.array(rets)
    arr_wins = np.array(wins)

    return {
        "method": "block_day",
        "n_trades": n,
        "n_dates": n_dates,
        "n_rep_ok": len(pfs),
        # PF
        "pf_mean": float(arr_pf.mean()),
        "pf_median": float(np.median(arr_pf)),
        "pf_ci": (float(np.percentile(arr_pf, 5)),
                  float(np.percentile(arr_pf, 95))),
        "p_pf_gt_1": float((arr_pf > 1.0).mean()),
        # total return
        "ret_mean": float(arr_rets.mean()),
        "ret_ci": (float(np.percentile(arr_rets, 5)),
                   float(np.percentile(arr_rets, 95))),
        "p_ret_gt_0": float((arr_rets > 0).mean()),
        # win rate
        "win_mean": float(arr_wins.mean()),
        "win_ci": (float(np.percentile(arr_wins, 5)),
                   float(np.percentile(arr_wins, 95))),
    }


def block_bootstrap_drawdown(trades, n_rep=500, seed=42):
    """
    Block bootstrap روی max drawdown.
    ورودی: DataFrame trades با ستون‌های date و net_ret.
    """
    if len(trades) < 20:
        return {"error": "too few trades"}
    t = trades.copy()
    if "date" not in t.columns:
        t["date"] = pd.to_datetime(t["exit_time"]).dt.date

    dates = np.array(sorted(t["date"].unique()))
    n_dates = len(dates)
    if n_dates < 10:
        return {"error": "too few dates"}

    by_date = _group_by_date(t)
    rng = np.random.default_rng(seed)

    dds = []
    for _ in range(n_rep):
        chosen = rng.integers(0, n_dates, size=n_dates)
        blocks = [by_date[dates[i]] for i in chosen]
        sample = pd.concat(blocks, ignore_index=True).sort_values("entry_time")
        equity = (1 + sample["net_ret"]).cumprod()
        dd = (equity / equity.cummax() - 1).min()
        dds.append(float(dd))

    arr = np.array(dds)
    return {
        "dd_mean": float(arr.mean()),
        "dd_ci": (float(np.percentile(arr, 5)),
                  float(np.percentile(arr, 95))),
        "dd_worst": float(arr.min()),
    }