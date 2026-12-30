"""محاسبه‌ی حجم پوزیشن، R:R، و مارجین."""
PIP_SIZES = {
    "EURUSD": 0.0001, "GBPUSD": 0.0001, "USDJPY": 0.01,
    "EURGBP": 0.0001, "XAUUSD": 0.1, "BTCUSD": 1.0,
}
PIP_VALUE_PER_LOT_USD = {
    "EURUSD": 10.0, "GBPUSD": 10.0, "USDJPY": 6.67,
    "EURGBP": 12.7, "XAUUSD": 10.0, "BTCUSD": 1.0,
}


def calculate_position(account_balance, risk_percent,
                       entry_price, sl_price, tp_price,
                       pair="EURUSD", leverage=100):
    pip_size = PIP_SIZES.get(pair, 0.0001)
    pip_value = PIP_VALUE_PER_LOT_USD.get(pair, 10.0)

    risk_usd = account_balance * risk_percent / 100.0
    sl_distance = abs(entry_price - sl_price)
    tp_distance = abs(tp_price - entry_price)
    if sl_distance == 0:
        return {"error": "SL distance is zero"}

    sl_pips = sl_distance / pip_size
    tp_pips = tp_distance / pip_size

    lot_size = risk_usd / (sl_pips * pip_value) if sl_pips * pip_value > 0 else 0
    lot_size = round(lot_size, 2)

    rr_ratio = tp_pips / sl_pips if sl_pips > 0 else 0

    if pair == "BTCUSD":
        notional = lot_size * entry_price
    else:
        if pair.endswith("USD") and pair != "EURUSD":
            notional = lot_size * 100_000
        else:
            notional = lot_size * 100_000 * entry_price
    margin_usd = notional / leverage

    return {
        "pair": pair,
        "risk_usd": round(risk_usd, 2),
        "risk_percent": risk_percent,
        "sl_pips": round(sl_pips, 1),
        "tp_pips": round(tp_pips, 1),
        "rr_ratio": round(rr_ratio, 2),
        "lot_size": lot_size,
        "notional_usd": round(notional, 2),
        "margin_usd": round(margin_usd, 2),
        "leverage": leverage,
    }


def max_concurrent_positions(account_balance, risk_percent,
                             max_total_risk_percent=5.0,
                             margin_per_position_usd=10.0):
    by_risk = int(max_total_risk_percent / risk_percent) if risk_percent > 0 else 999
    by_margin = int(account_balance / margin_per_position_usd) if margin_per_position_usd > 0 else 999
    return {
        "max_by_risk": by_risk,
        "max_by_margin": by_margin,
        "recommended": min(by_risk, by_margin),
        "total_risk_at_max": by_risk * risk_percent,
    }