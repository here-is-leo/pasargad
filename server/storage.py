"""SQLite storage for signals."""
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(__file__).parent.parent / "logs" / "signals.db"
DB_PATH.parent.mkdir(exist_ok=True)


def init_db():
    conn = sqlite3.connect(DB_PATH)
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
    conn.commit()
    conn.close()


def _get(sig, *keys):
    for k in keys:
        if k in sig and sig[k] is not None:
            return sig[k]
    return None


def log_signal(sig):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO signals
        (fired_at, signal_time, action, p_success, threshold, fire,
         reason, last_close, tp_price, sl_price)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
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
    ))
    conn.commit()
    conn.close()


def recent_signals(limit=50):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM signals ORDER BY id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def fired_signals(limit=50):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM signals WHERE fire = 1 ORDER BY id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]