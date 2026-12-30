"""FastAPI signal server — 5m + 4h + forecast + risk + chart."""
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from contextlib import asynccontextmanager
from pathlib import Path
import pytz
import pandas as pd

from predictor import Predictor, Predictor4h
from storage import init_db, log_signal, recent_signals, fired_signals

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
predictor = None
predictor_4h = None
scheduler = None


# ══════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════

def _snap_to_candle(ts_unix: int, candles: list, t_min: int, t_max: int) -> int:
    if ts_unix >= t_max:
        return t_max
    if ts_unix <= t_min:
        return t_min
    lo, hi = 0, len(candles) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if candles[mid]["time"] <= ts_unix:
            lo = mid
        else:
            hi = mid - 1
    return candles[lo]["time"]


def run_prediction():
    global predictor
    if predictor is None:
        return {"error": "predictor not ready"}
    try:
        sig = predictor.predict_latest()
        if sig.get("error"):
            print(f"[SKIP] {sig.get('error')}")
            return sig
        if sig.get("action") is None:
            print(f"[SKIP] {sig.get('reason')}")
            return sig

        log_signal(sig)

        if sig.get("fire"):
            pos = sig.get("position", {})
            print(f"[FIRE] {sig['action']} p={sig['p_success']:.3f} "
                  f"@ {sig['entry']:.5f} lot={pos.get('lot_size')} "
                  f"rr={pos.get('rr_ratio')}")
        else:
            print(f"[--]   {sig.get('reason')} "
                  f"p={sig.get('p_success', 0):.3f}")
        return sig
    except Exception as e:
        print(f"[ERR] {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, predictor_4h, scheduler
    print("initializing...")
    init_db()
    predictor = Predictor()

    try:
        model_4h_path = Path(__file__).parent.parent / "models" / "lgb_4h.pkl"
        if model_4h_path.exists():
            predictor_4h = Predictor4h(model_path=model_4h_path)
        else:
            print(f"[WARN] 4h model not found: {model_4h_path}")
    except Exception as e:
        print(f"[WARN] 4h predictor failed: {e}")
        predictor_4h = None

    print("starting scheduler...")
    scheduler = BackgroundScheduler(timezone=pytz.UTC)
    scheduler.add_job(
        run_prediction,
        CronTrigger(minute="*/5", second=15, timezone=pytz.UTC),
        id="predict_5m", max_instances=1,
    )
    scheduler.start()
    run_prediction()
    yield
    scheduler.shutdown()
    print("shutdown complete")


app = FastAPI(title="Pasargad · FX Signal Server", lifespan=lifespan)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ══════════════════════════════════════════════════════════════════
# Pages
# ══════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(
        "dashboard.html",
        {"request": request},
    )


# ══════════════════════════════════════════════════════════════════
# Signal API
# ══════════════════════════════════════════════════════════════════

@app.get("/api/signal")
async def api_signal():
    return JSONResponse(predictor.predict_latest())


@app.get("/api/signal/4h")
async def api_signal_4h():
    if predictor_4h is None:
        return JSONResponse(
            {"error": "4h model not loaded"},
            status_code=503,
        )
    return JSONResponse(predictor_4h.predict_latest())


@app.get("/api/forecast")
async def api_forecast():
    """پیش‌بینی آینده: جهت + مخروط ATR + MTF confluence + regime."""
    return JSONResponse(predictor.forecast_latest())


@app.get("/api/signals/recent")
async def api_recent(limit: int = 50):
    return JSONResponse(recent_signals(limit=limit))


@app.get("/api/signals/fired")
async def api_fired(limit: int = 50):
    return JSONResponse(fired_signals(limit=limit))


# ══════════════════════════════════════════════════════════════════
# Chart data — candles + markers + boxes + forecast
# ══════════════════════════════════════════════════════════════════

@app.get("/api/chart-data")
async def api_chart_data(limit: int = 500):
    try:
        df_raw = predictor.fetch_latest_data(period="60d")
        if df_raw.empty:
            return JSONResponse({"candles": [], "markers": [],
                                 "signals": [], "forecast": None})

        df_raw = df_raw.tail(limit)

        candles = []
        for ts, row in df_raw.iterrows():
            candles.append({
                "time": int(ts.timestamp()),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            })
        if not candles:
            return JSONResponse({"candles": [], "markers": [],
                                 "signals": [], "forecast": None})

        t_min = candles[0]["time"]
        t_max = candles[-1]["time"]

        sigs = recent_signals(limit=300)

        best_by_key = {}
        for s in sigs:
            if not s.get("signal_time") or s.get("p_success") is None:
                continue
            action = s.get("action") or ""
            if action not in ("LONG", "SHORT"):
                continue
            entry = s.get("last_close")
            tp = s.get("tp_price")
            sl = s.get("sl_price")
            if entry is None or tp is None or sl is None:
                continue
            if entry <= 0 or tp <= 0 or sl <= 0:
                continue
            try:
                ts_obj = pd.Timestamp(s["signal_time"])
                if ts_obj.tzinfo is None:
                    ts_obj = ts_obj.tz_localize("UTC")
                ts_unix = int(ts_obj.timestamp())
            except Exception:
                continue
            snapped = _snap_to_candle(ts_unix, candles, t_min, t_max)
            key = (snapped, action)
            prev = best_by_key.get(key)
            if prev is None:
                best_by_key[key] = (s, snapped)
            else:
                prev_s, _ = prev
                s_rank = (bool(s.get("fire")),
                          int(s.get("id", 0) or 0))
                p_rank = (bool(prev_s.get("fire")),
                          int(prev_s.get("id", 0) or 0))
                if s_rank > p_rank:
                    best_by_key[key] = (s, snapped)

        markers = []
        chart_signals = []
        for (s, snapped) in best_by_key.values():
            action = s["action"]
            p = float(s["p_success"])
            fire = bool(s.get("fire"))
            if action == "LONG":
                position, shape = "belowBar", "arrowUp"
                color = "#22c55e" if fire else "#64748b"
            else:
                position, shape = "aboveBar", "arrowDown"
                color = "#ef4444" if fire else "#64748b"
            markers.append({
                "time": snapped,
                "position": position, "color": color, "shape": shape,
                "text": f"{'★ ' if fire else ''}{action} {p:.2f}",
                "size": 2.4 if fire else 1.8,
            })
            chart_signals.append({
                "time": snapped, "action": action,
                "p_success": p, "fire": fire,
                "entry": float(s["last_close"]),
                "tp": float(s["tp_price"]),
                "sl": float(s["sl_price"]),
                "horizon_minutes": 90,
            })
        markers.sort(key=lambda m: m["time"])
        chart_signals.sort(key=lambda x: x["time"])

        # forecast (for cone overlay)
        forecast = None
        try:
            forecast = predictor.forecast_latest()
        except Exception as e:
            print(f"[forecast] {e}")

        return JSONResponse({
            "candles": candles,
            "markers": markers,
            "signals": chart_signals,
            "forecast": forecast,
            "range": {"from": t_min, "to": t_max,
                      "n_candles": len(candles)},
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════════
# Health
# ══════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "predictor_loaded": predictor is not None,
        "predictor_4h_loaded": predictor_4h is not None,
        "scheduler_running": scheduler is not None and scheduler.running,
    }


@app.post("/api/run-once")
async def api_run_once():
    return JSONResponse(run_prediction())