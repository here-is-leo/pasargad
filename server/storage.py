"""SQLite storage for signals — including the Phase-5 PA research record.

Every breakout signal is logged exactly once per (signal_time, action):
a partial UNIQUE index makes logging idempotent, so repeated scheduler
runs, manual runs, and restarts cannot create duplicate records. Rows
with a NULL signal_time or action (historical no-signal entries) are
not constrained and are preserved by the migration.

Phase 5 (section 10 of the project spec) adds:
- context columns (strategy, pattern, 4h structure direction, zone
  level/flags, ATR, SL/TP levels, entry reference, risk in pips)
- outcome columns resolved append-only: a row's outcome is written
  once and never overwritten (losses cannot be deleted or edited);
  re-resolution is a no-op for already-resolved rows
- track_record(): live statistics from resolved outcomes only
"""
import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

_DEFAULT_DB_PATH = Path(__file__).parent.parent / "logs" / "signals.db"

_CONTEXT_COLUMNS = {
    "strategy": "TEXT",
    "pattern": "TEXT",
    "trend": "INTEGER",
    "dir_ok": "INTEGER",
    "zone_ok": "INTEGER",
    "zone_active": "INTEGER",
    "zone_level": "REAL",
    "zone_dist_atr": "REAL",
    "atr": "REAL",
    "entry_ref": "REAL",
    "sl_level": "REAL",
    "tp_level": "REAL",
    "risk_pips": "REAL",
    "halted": "INTEGER",
}
_OUTCOME_COLUMNS = {
    "outcome": "TEXT",          # tp / sl / timeout / gap_exit / entry_gap_stop / sl_1m / tp_1m / sl_unresolved
    "exit_time": "TEXT",
    "exit_price": "REAL",
    "gross_R": "REAL",
    "net_R": "REAL",
    "resolved_at": "TEXT",
}


def db_path() -> Path:
    """DB location; overridable with PASARGAD_DB_PATH (used by tests)."""
    return Path(os.getenv("PASARGAD_DB_PATH") or _DEFAULT_DB_PATH)


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def _add_missing_columns(conn):
    """Idempotent migration: add Phase-5 columns if absent."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(signals)")}
    for name, decl in {**_CONTEXT_COLUMNS, **_OUTCOME_COLUMNS}.items():
        if name not in have:
            conn.execute(f"ALTER TABLE signals ADD COLUMN {name} {decl}")


def init_db():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fired_at TEXT NOT NULL,
            signal_time TEXT,
            action TEXT,
            p_success REAL,
            threshold REAL,
            fire INTEGER,
            reason TEXT,
            last_close REAL,
            tp_price REAL,
            sl_price REAL
        )
    """)
    _add_missing_columns(conn)
    # Migration for databases created before the unique constraint:
    # collapse legacy duplicates per (signal_time, action), keeping the
    # FIRST record (the log is append-only; earliest assessment wins).
    conn.executescript("""
        DELETE FROM signals
        WHERE signal_time IS NOT NULL AND action IS NOT NULL
          AND id NOT IN (
            SELECT MIN(id) FROM signals
            WHERE signal_time IS NOT NULL AND action IS NOT NULL
            GROUP BY signal_time, action
          );
    """)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS uq_signals_time_action
        ON signals(signal_time, action)
        WHERE signal_time IS NOT NULL AND action IS NOT NULL
    """)
    conn.commit()
    conn.close()


def _get(sig, *keys):
    for k in keys:
        if k in sig and sig[k] is not None:
            return sig[k]
    return None


def log_signal(sig) -> bool:
    """Insert one signal row; idempotent per (signal_time, action).

    Returns True if a new row was inserted, False when an identical
    (signal_time, action) row already exists (duplicate suppressed).
    Context columns (Phase 5) are stored when present.
    """
    conn = _connect()
    ctx = {k: _get(sig, k) for k in _CONTEXT_COLUMNS}
    cols = ["fired_at", "signal_time", "action", "p_success", "threshold",
            "fire", "reason", "last_close", "tp_price", "sl_price"]
    vals = [
        datetime.now(timezone.utc).isoformat(),
        sig.get("timestamp") or sig.get("signal_time"),
        sig.get("action"),
        sig.get("p_success"),
        sig.get("threshold"),
        int(bool(sig.get("fire"))),
        sig.get("reason"),
        _get(sig, "entry", "last_close"),
        _get(sig, "tp", "tp_price_est", "tp_price"),
        _get(sig, "sl", "sl_price_est", "sl_price"),
    ]
    for k in _CONTEXT_COLUMNS:
        cols.append(k)
        vals.append(ctx[k])
    marks = ",".join("?" * len(cols))
    cur = conn.execute(
        f"INSERT OR IGNORE INTO signals ({','.join(cols)}) VALUES ({marks})",
        vals,
    )
    conn.commit()
    inserted = cur.rowcount > 0
    conn.close()
    return inserted


def open_signals(limit=200):
    """Signal rows logged with context that have no outcome yet."""
    conn = _connect()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM signals
        WHERE strategy IS NOT NULL AND outcome IS NULL
        ORDER BY id ASC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def resolve_signal(signal_id: int, outcome: str, exit_time, exit_price,
                   gross_R, net_R) -> bool:
    """Write the outcome of a signal exactly once (append-only).

    Returns True if this call resolved the row; False if it was already
    resolved (no overwrite — losing trades cannot be edited away).
    """
    conn = _connect()
    cur = conn.execute("""
        UPDATE signals
        SET outcome=?, exit_time=?, exit_price=?, gross_R=?, net_R=?,
            resolved_at=?
        WHERE id=? AND outcome IS NULL
    """, (outcome,
          exit_time.isoformat() if hasattr(exit_time, "isoformat") else exit_time,
          float(exit_price), float(gross_R), float(net_R),
          datetime.now(timezone.utc).isoformat(), int(signal_id)))
    conn.commit()
    resolved = cur.rowcount > 0
    conn.close()
    return resolved


def mark_halted(signal_id: int):
    """Mark a signal as suppressed by a halt rule (before resolution)."""
    conn = _connect()
    conn.execute("UPDATE signals SET halted=1 WHERE id=?", (int(signal_id),))
    conn.commit()
    conn.close()


def recent_signals(limit=50):
    conn = _connect()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM signals ORDER BY id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def fired_signals(limit=50):
    conn = _connect()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM signals WHERE fire = 1 ORDER BY id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def track_record(only_fired: bool = False):
    """آمار واقعی کارنامه — فقط از ردیف‌های «حل‌شده».

    بدون هیچ امتیاز ساختگی: n، نرخ برد، PF (خالص)، میانگین R،
    مجموع R و تفکیک ساده‌ی خروج‌ها. ردیف‌های حل‌نشده شمرده نمی‌شوند.
    """
    conn = _connect()
    conn.row_factory = sqlite3.Row
    where = "outcome IS NOT NULL" + (" AND fire=1" if only_fired else "")
    rows = conn.execute(f"""
        SELECT net_R, outcome, exit_time FROM signals WHERE {where}
    """).fetchall()
    conn.close()
    n = len(rows)
    if n == 0:
        return {"n": 0, "win_rate": None, "profit_factor": None,
                "mean_R": None, "sum_R": None, "outcomes": {},
                "note": "هیچ سیگنال حل‌شده‌ای هنوز وجود ندارد"}
    net = [r["net_R"] for r in rows if r["net_R"] is not None]
    wins = sum(1 for v in net if v > 0)
    losses = sum(1 for v in net if v <= 0)
    gross_win = sum(v for v in net if v > 0)
    gross_loss = abs(sum(v for v in net if v <= 0))
    from backtest import profit_factor  # تعریف واحد PF
    outcomes = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    return {
        "n": n,
        "n_open": None,
        "win_rate": wins / n,
        "profit_factor": profit_factor(net),
        "mean_R": sum(net) / len(net),
        "sum_R": sum(net),
        "outcomes": outcomes,
    }
