"""Tests for the signal store (server/storage.py).

Phase 0 found: no uniqueness anywhere, so a signal that stayed "fresh"
for three scheduler runs produced 3-4 duplicate rows, and the only
fire-once guard lived in predictor memory (_last_fired_ts) — lost on
every restart.
"""
import sqlite3

import pytest


SIG = {
    "timestamp": "2026-03-02 00:00:00+00:00",
    "action": "LONG",
    "p_success": 0.62,
    "threshold": 0.60,
    "fire": True,
    "reason": "signal",
    "entry": 1.0700,
    "tp": 1.0720,
    "sl": 1.0680,
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PASARGAD_DB_PATH", str(tmp_path / "signals.db"))
    import storage
    storage.init_db()
    return storage


def test_same_signal_logged_once_across_restart(store):
    assert store.log_signal(SIG) is True
    assert store.log_signal(SIG) is False          # same candle: suppressed
    store.init_db()                                 # simulated restart
    assert store.log_signal(SIG) is False           # still suppressed
    assert len(store.recent_signals()) == 1


def test_different_candle_and_action_log_separately(store):
    assert store.log_signal(SIG) is True
    assert store.log_signal({**SIG, "timestamp": "2026-03-02 00:05:00+00:00"}) is True
    assert store.log_signal({**SIG, "action": "SHORT"}) is True
    assert len(store.recent_signals()) == 3


def test_fired_signals_filter(store):
    store.log_signal(SIG)
    store.log_signal({**SIG, "timestamp": "2026-03-02 00:05:00+00:00",
                      "fire": False, "action": "SHORT",
                      "reason": "below_threshold"})
    fired = store.fired_signals()
    assert len(fired) == 1
    assert fired[0]["action"] == "LONG"
    assert fired[0]["fire"] == 1


def test_migration_collapses_legacy_duplicates(store, tmp_path, monkeypatch):
    """A pre-constraint database with duplicates and NULL-action rows:
    duplicates collapse to the first record; NULL rows are preserved."""
    path = tmp_path / "legacy.db"
    monkeypatch.setenv("PASARGAD_DB_PATH", str(path))
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fired_at TEXT NOT NULL, signal_time TEXT, action TEXT,
            p_success REAL, threshold REAL, fire INTEGER, reason TEXT,
            last_close REAL, tp_price REAL, sl_price REAL)
    """)
    rows = [
        ("t0", "S1", "LONG", 0.61, 1),   # id 1 — first, must survive
        ("t1", "S1", "LONG", 0.62, 1),   # id 2 — legacy duplicate
        ("t2", "S1", "LONG", 0.63, 1),   # id 3 — legacy duplicate
        ("t3", None, None, None, 0),     # id 4 — no-signal row, keep
        ("t4", None, None, None, 0),     # id 5 — no-signal row, keep
        ("t5", "S1", "SHORT", 0.40, 0),  # id 6 — different action, keep
    ]
    for r in rows:
        conn.execute(
            "INSERT INTO signals (fired_at, signal_time, action, "
            "p_success, fire) VALUES (?,?,?,?,?)", r)
    conn.commit()
    conn.close()

    import importlib
    import storage
    importlib.reload(storage)
    storage.init_db()

    all_rows = storage.recent_signals(limit=100)
    s1_long = [r for r in all_rows if r["signal_time"] == "S1" and r["action"] == "LONG"]
    nulls = [r for r in all_rows if r["action"] is None]
    shorts = [r for r in all_rows if r["action"] == "SHORT"]
    assert len(s1_long) == 1 and s1_long[0]["id"] == 1 and s1_long[0]["p_success"] == 0.61
    assert len(nulls) == 2
    assert len(shorts) == 1


def test_migration_is_idempotent(store, tmp_path, monkeypatch):
    monkeypatch.setenv("PASARGAD_DB_PATH", str(tmp_path / "migrate.db"))
    import storage
    storage.init_db()
    storage.log_signal(SIG)
    storage.init_db()
    storage.init_db()
    assert len(storage.recent_signals()) == 1
