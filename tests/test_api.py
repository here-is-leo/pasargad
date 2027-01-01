"""API behavior tests (server/app.py + predictor purity).

The scheduler (and only the scheduler) computes and logs signals.
GET endpoints must be read-only: they may not write to the signal log
or mutate predictor state.
"""
import pytest
from fastapi.testclient import TestClient


def _sig_dict():
    return {
        "timeframe": "5m",
        "timestamp": "2026-03-02 00:00:00+00:00",
        "now": "2026-03-02 00:00:00+00:00",
        "action": "LONG",
        "direction": 1,
        "primary_direction": 1,
        "p_success": 0.62,
        "threshold": 0.60,
        "fire": True,
        "reason": "signal",
        "entry": 1.0700,
        "tp": 1.0720,
        "sl": 1.0680,
        "atr": 0.0010,
        "atr_norm": 0.0009,
        "tp_bps": 18.7,
        "sl_bps": 18.7,
        "horizon_candles": 18,
        "horizon_minutes": 90,
        "age_candles": 0,
        "position": {"lot_size": 0.16, "rr_ratio": 2.0, "margin_usd": 17.1},
        "max_concurrent": 5,
    }


class FakePredictor:
    def predict_latest(self):
        return _sig_dict()

    def forecast_latest(self):
        return {"timestamp": "2026-03-02 00:00:00+00:00"}


@pytest.fixture
def app_module(tmp_path, monkeypatch):
    monkeypatch.setenv("PASARGAD_DB_PATH", str(tmp_path / "signals.db"))
    import storage
    storage.init_db()
    import app as app_module
    app_module.predictor = FakePredictor()
    app_module.predictor_4h = None
    return app_module


def test_get_signal_is_read_only(app_module):
    """GET /api/signal must not log anything."""
    import storage
    client = TestClient(app_module.app)
    before = len(storage.recent_signals(1000))
    assert client.get("/api/signal").status_code == 200
    assert client.get("/api/signal").status_code == 200
    assert len(storage.recent_signals(1000)) == before


def test_scheduler_path_logs_exactly_once(app_module):
    """run_prediction (what the scheduler invokes) logs; duplicates are
    suppressed by the storage layer even when called twice."""
    import storage
    app_module.run_prediction()
    app_module.run_prediction()
    rows = storage.recent_signals(1000)
    assert len(rows) == 1
    assert rows[0]["action"] == "LONG"
    assert rows[0]["fire"] == 1


def test_run_prediction_handles_stale_signal(app_module):
    """A stale signal (p_success=None, fire=False) must be logged and
    returned without error. Found by the live smoke test: the logging
    print formatted None with ':.3f' and the broad except turned a
    logged-but-errored run into an error response."""
    import storage

    class StalePredictor:
        def predict_latest(self):
            return {
                "timeframe": "5m",
                "timestamp": "2026-03-02 00:00:00+00:00",
                "now": "2026-03-02 01:00:00+00:00",
                "action": "SHORT", "direction": -1,
                "signal": None, "p_success": None,
                "fire": False,
                "reason": "stale_signal (age=11 candles)",
                "last_close": 1.0542, "age_candles": 11,
            }

    app_module.predictor = StalePredictor()
    out = app_module.run_prediction()
    assert "error" not in out
    assert out["action"] == "SHORT"
    rows = storage.recent_signals(1000)
    assert len(rows) == 1
    assert rows[0]["fire"] == 0
    assert rows[0]["reason"] == "stale_signal (age=11 candles)"


def test_get_forecast_and_recent_are_read_only(app_module):
    import storage
    client = TestClient(app_module.app)
    assert client.get("/api/forecast").status_code == 200
    assert client.get("/api/signals/recent").status_code == 200
    # /api/signal/4h reports the stub predictor as unavailable
    r = client.get("/api/signal/4h")
    assert r.status_code == 503
    assert len(storage.recent_signals(1000)) == 0


def test_signal_returns_503_when_predictor_not_loaded(app_module):
    app_module.predictor = None
    client = TestClient(app_module.app)
    assert client.get("/api/signal").status_code == 503
    assert client.get("/api/forecast").status_code == 503
    assert client.get("/api/chart-data").status_code == 503


def test_run_once_is_disabled_by_default(app_module):
    """Unauthenticated/unconfigured manual runs must not be possible."""
    import storage
    client = TestClient(app_module.app)
    r = client.post("/api/run-once")
    assert r.status_code == 403
    assert len(storage.recent_signals(1000)) == 0


def test_run_once_enabled_via_env(app_module, monkeypatch):
    import storage
    monkeypatch.setenv("PASARGAD_ENABLE_RUN_ONCE", "1")
    client = TestClient(app_module.app)
    r = client.post("/api/run-once")
    assert r.status_code == 200
    assert r.json()["action"] == "LONG"
    assert len(storage.recent_signals(1000)) == 1


def test_lifespan_degrades_gracefully_on_model_load_failure(tmp_path, monkeypatch):
    """Fresh-clone scenario: the 5m model file is missing. Phase 0
    verified uvicorn crashed with an unhandled FileNotFoundError; the
    server must instead start degraded and answer /health."""
    monkeypatch.setenv("PASARGAD_DB_PATH", str(tmp_path / "signals.db"))
    monkeypatch.setenv("PASARGAD_DISABLE_SCHEDULER", "1")

    import app as app_module

    def _boom(*args, **kwargs):
        raise FileNotFoundError("models/lgb_lb15.pkl (simulated fresh clone)")

    monkeypatch.setattr(app_module, "Predictor", _boom)
    monkeypatch.setattr(app_module, "predictor", None)
    monkeypatch.setattr(app_module, "predictor_4h", None)
    monkeypatch.setattr(app_module, "scheduler", None)

    with TestClient(app_module.app) as client:
        h = client.get("/health").json()
        assert h["status"] == "degraded"
        assert h["predictor_loaded"] is False
        assert h["scheduler_running"] is False
        assert client.get("/api/signal").status_code == 503
        # the dashboard page itself still renders
        assert client.get("/").status_code == 200
