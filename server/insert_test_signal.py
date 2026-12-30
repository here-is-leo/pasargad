from datetime import datetime, timezone
from storage import init_db, log_signal

init_db()

sig = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "action": "SHORT",
    "p_success": 0.62,
    "threshold": 0.60,
    "fire": True,
    "reason": "test_signal",
    "entry": 1.06100,
    "tp": 1.05950,
    "sl": 1.06250,
    "atr": 0.00075,
    "atr_norm": 0.00070,
    "tp_bps": 14,
    "sl_bps": 14,
    "position": {
        "lot_size": 0.01, "risk_usd": 10.0, "rr_ratio": 1.0,
        "margin_usd": 10.7, "leverage": 100,
        "sl_pips": 15.0, "tp_pips": 15.0,
    },
    "max_concurrent": 5,
}
log_signal(sig)
print("inserted test signal")