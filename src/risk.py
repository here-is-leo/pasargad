"""محاسبه‌ی حجم پوزیشن، R:R، و مارجین بر اساس ریسک مشخص.

Single canonical implementation (server/risk.py was a diverged copy and
has been removed). Behavior-preserving merge of the two Phase-0 copies:
src/risk.py's fuller result fields plus server/risk.py's zero-risk guard.
Lot sizing rounds DOWN to the broker step (0.01) so the realized risk
never exceeds the stated budget.
"""

import math

PIP_SIZES = {
    "EURUSD": 0.0001,
    "GBPUSD": 0.0001,
    "USDJPY": 0.01,
    "EURGBP": 0.0001,
    "XAUUSD": 0.1,
    "BTCUSD": 1.0,
}

# pip value per 1 standard lot, when account is USD
# (approximate; for exact value, multiply by current quote for XXX/USD pairs)
PIP_VALUE_PER_LOT_USD = {
    "EURUSD": 10.0,
    "GBPUSD": 10.0,
    "USDJPY": 6.67,   # approx at 150
    "EURGBP": 12.7,   # approx at 1.27
    "XAUUSD": 10.0,   # 1 lot = 100 oz, 1 pip = $0.1 → $10
    "BTCUSD": 1.0,    # depends on exchange contract
}


def calculate_position(account_balance: float,
                       risk_percent: float,
                       entry_price: float,
                       sl_price: float,
                       tp_price: float,
                       pair: str = "EURUSD",
                       leverage: int = 100) -> dict:
    """
    محاسبه‌ی حجم پوزیشن بر اساس ریسک.

    Args:
        account_balance: موجودی حساب (USD)
        risk_percent: درصد ریسک هر معامله (مثلاً 1.0 برای ۱٪)
        entry_price: قیمت ورود
        sl_price: قیمت استاپ‌لاس
        tp_price: قیمت تیک‌پرافیت
        pair: جفت‌ارز
        leverage: لوریج (برای محاسبه‌ی مارجین)

    Returns:
        dict با lot_size، risk_usd، R:R، مارجین، و ...
    """
    pip_size = PIP_SIZES.get(pair, 0.0001)
    pip_value = PIP_VALUE_PER_LOT_USD.get(pair, 10.0)

    risk_usd = account_balance * risk_percent / 100.0
    sl_distance = abs(entry_price - sl_price)
    tp_distance = abs(tp_price - entry_price)

    if sl_distance == 0:
        return {"error": "SL distance is zero"}

    sl_pips = sl_distance / pip_size
    tp_pips = tp_distance / pip_size

    # lot size: risk_usd / (sl_pips × pip_value_per_lot)
    # Round DOWN to the 0.01 broker step: round() could overshoot the
    # stated risk budget (Phase 0 measured 0.16667 -> 0.17 lots = $10.20
    # risk on a $10 budget).
    lot_exact = risk_usd / (sl_pips * pip_value) if sl_pips * pip_value > 0 else 0.0
    lot_size = math.floor(lot_exact * 100) / 100

    # R:R
    rr_ratio = tp_pips / sl_pips if sl_pips > 0 else 0

    # margin required
    # For EURUSD: 1 lot = 100,000 units × entry_price / leverage
    # Simplification: notional = lot_size × 100,000 (for FX), margin = notional / leverage
    if pair == "BTCUSD":
        notional = lot_size * entry_price
    else:
        notional = lot_size * 100_000 * entry_price  # for EURUSD ~ $107k per lot
        if pair.startswith("USD"):
            # USD-base pairs (e.g., USDJPY): notional is in USD directly.
            # The old condition used endswith("USD"), which never matched
            # USDJPY and multiplied its notional by the JPY quote.
            notional = lot_size * 100_000
    margin_usd = notional / leverage

    result = {
        "pair": pair,
        "account_balance": account_balance,
        "risk_percent": risk_percent,
        "risk_usd": round(risk_usd, 2),
        "entry_price": entry_price,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "sl_pips": round(sl_pips, 1),
        "tp_pips": round(tp_pips, 1),
        "rr_ratio": round(rr_ratio, 2),
        "lot_size": lot_size,
        "lot_size_exact": round(lot_exact, 6),
        "pip_value_per_lot": pip_value,
        "notional_usd": round(notional, 2),
        "margin_usd": round(margin_usd, 2),
        "leverage": leverage,
    }
    if lot_size == 0:
        result["warning"] = (
            "lot_size is 0 after rounding down: risk budget is below the "
            "0.01-lot broker minimum"
        )
    return result


def max_concurrent_positions(account_balance: float,
                             risk_percent: float,
                             max_total_risk_percent: float = 5.0,
                             margin_per_position_usd: float = 10.0) -> dict:
    """
    چقدر پوزیشن هم‌زمان می‌توان باز کرد؟
    """
    by_risk = int(max_total_risk_percent / risk_percent) if risk_percent > 0 else 999
    by_margin = int(account_balance / margin_per_position_usd) if margin_per_position_usd > 0 else 999
    return {
        "max_by_risk": by_risk,
        "max_by_margin": by_margin,
        "recommended": min(by_risk, by_margin),
        "total_risk_at_max": by_risk * risk_percent,
    }


if __name__ == "__main__":
    # مثال: حساب ۱۰۰۰ دلاری، ریسک ۱٪، 4h EURUSD
    entry = 1.0700
    atr = 0.0050  # 50 pips = 50 bps (typical 4h ATR)
    tp = entry + 2 * atr   # 100 pips
    sl = entry - 2 * atr   # 100 pips

    result = calculate_position(
        account_balance=1000,
        risk_percent=1.0,
        entry_price=entry,
        sl_price=sl,
        tp_price=tp,
        pair="EURUSD",
        leverage=100,
    )
    for k, v in result.items():
        print(f"{k}: {v}")

    print("\n--- max concurrent ---")
    mc = max_concurrent_positions(1000, 1.0, max_total_risk_percent=5.0,
                                  margin_per_position_usd=result["margin_usd"])
    for k, v in mc.items():
        print(f"{k}: {v}")
