"""بارگذاری مدل و پیش‌بینی — 5m + 4h + forecast cone."""
import pickle
import time
import numpy as np
import pandas as pd
from pathlib import Path
import yfinance as yf

from config import (ACCOUNT_BALANCE_USD, RISK_PERCENT_PER_TRADE,
                    LEVERAGE, MAX_CONCURRENT_POSITIONS, DEFAULT_PAIR)
from risk import calculate_position, max_concurrent_positions

from sys import path as syspath
syspath.insert(0, str(Path(__file__).parent.parent / "src"))

from features_v2_mtf_only import (
    build_extended_features_mtf_only, select_features_v2_mtf_only
)

MODEL_PATH = Path(__file__).parent.parent / "models" / "lgb_lb15.pkl"
MIN_ATR_NORM = 0.0003  # 3 bps


class Predictor:
    def __init__(self, model_path=MODEL_PATH):
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.features = data["features"]
        self.lookback = data["lookback"]
        self.threshold = data["threshold"]
        self.tp_mult = data["tp_mult"]
        self.sl_mult = data["sl_mult"]
        self.horizon = data.get("horizon", 18)
        self.trained_at = data["trained_at"]

        self._raw_cache = None
        self._raw_cache_ts = None
        self._raw_cache_period = None
        self._last_fired_ts = None

        print(f"loaded model from {model_path}")
        print(f"  trained_at: {self.trained_at}")
        print(f"  features: {len(self.features)}, threshold: {self.threshold}")
        print(f"  horizon: {self.horizon} candles")
        print(f"  min_atr_norm: {MIN_ATR_NORM*10000:.1f} bps")

    def _primary_breakout(self, df, lookback=None):
        lb = lookback or self.lookback
        hi = df["high"].rolling(lb).max().shift(1)
        lo = df["low"].rolling(lb).min().shift(1)
        out = pd.Series(0, index=df.index)
        out[df["close"] > hi] = 1
        out[df["close"] < lo] = -1
        return out

    def fetch_latest_data(self, period="60d", cache_seconds=60):
        now = time.time()
        if (self._raw_cache is not None
                and self._raw_cache_ts is not None
                and self._raw_cache_period == period
                and now - self._raw_cache_ts < cache_seconds):
            return self._raw_cache

        df = yf.download(
            "EURUSD=X", interval="5m", period=period,
            progress=False, auto_adjust=False, repair=False,
        )
        if df is None or len(df) == 0:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns={
            "Open": "open", "High": "high", "Low": "low",
            "Close": "close", "Volume": "volume",
        })
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "timestamp"
        df = df[["open", "high", "low", "close", "volume"]].dropna()
        df = df[~df.index.duplicated(keep="first")]
        df = df[df["high"] > df["low"]].sort_index()

        now_utc = pd.Timestamp.utcnow()
        if len(df) > 0:
            last_ts = df.index[-1]
            if last_ts + pd.Timedelta(minutes=5) > now_utc:
                df = df.iloc[:-1]

        self._raw_cache = df
        self._raw_cache_ts = now
        self._raw_cache_period = period
        return df

    def predict_latest(self):
        """سیگنال برای آخرین کندل کامل‌شده."""
        df_raw = self.fetch_latest_data(period="60d")
        if len(df_raw) < 500:
            return {"error": "insufficient data", "rows": len(df_raw)}

        df = build_extended_features_mtf_only(df_raw)
        if len(df) < 30:
            return {"error": "not enough warmup", "rows": len(df)}

        missing = [f for f in self.features if f not in df.columns]
        if missing:
            return {"error": "missing features",
                    "n_missing": len(missing),
                    "missing_sample": missing[:10]}

        df["primary_direction"] = self._primary_breakout(df)
        candidate = df[df["primary_direction"] != 0]
        if len(candidate) == 0:
            return {"timestamp": str(df.index[-1]), "signal": None,
                    "reason": "no breakout signal",
                    "last_close": float(df["close"].iloc[-1])}

        last = candidate.iloc[-1]
        ts = candidate.index[-1]
        age = len(df) - 1 - df.index.get_loc(ts)
        if age > 3:
            return {"timestamp": str(ts), "signal": None,
                    "reason": f"signal too old ({age} candles ago)",
                    "last_close": float(df["close"].iloc[-1])}

        X_series = last[self.features]
        if X_series.isna().any():
            return {"error": "NaN in features",
                    "n_nan": int(X_series.isna().sum())}

        X = X_series.values.reshape(1, -1)
        p_success = float(self.model.predict(X)[0])

        direction = int(last["primary_direction"])
        action = "LONG" if direction == 1 else "SHORT"

        atr = float(last["atr_14"])
        atr_norm = float(last["atr_14_norm"])
        entry = float(last["close"])
        tp_price = entry + direction * self.tp_mult * atr
        sl_price = entry - direction * self.sl_mult * atr

        sig_ts_str = str(ts)
        if atr_norm < MIN_ATR_NORM:
            fire = False
            reason = f"atr_too_small ({atr_norm*10000:.2f} bps)"
        elif p_success < self.threshold:
            fire = False
            reason = "below_threshold"
        elif sig_ts_str == self._last_fired_ts:
            fire = False
            reason = "already_fired"
        else:
            fire = True
            reason = "signal"
            self._last_fired_ts = sig_ts_str

        pos = calculate_position(
            account_balance=ACCOUNT_BALANCE_USD,
            risk_percent=RISK_PERCENT_PER_TRADE,
            entry_price=entry,
            sl_price=sl_price,
            tp_price=tp_price,
            pair=DEFAULT_PAIR,
            leverage=LEVERAGE,
        )

        return {
            "timeframe": "5m",
            "timestamp": str(ts),
            "now": str(df.index[-1]),
            "action": action,
            "direction": direction,
            "primary_direction": direction,
            "p_success": p_success,
            "threshold": self.threshold,
            "fire": fire,
            "reason": reason,
            "entry": entry,
            "tp": tp_price,
            "sl": sl_price,
            "atr": atr,
            "atr_norm": atr_norm,
            "tp_bps": round(abs(tp_price - entry) / entry * 10000, 1),
            "sl_bps": round(abs(sl_price - entry) / entry * 10000, 1),
            "horizon_candles": self.horizon,
            "horizon_minutes": self.horizon * 5,
            "age_candles": int(age),
            "position": pos,
            "max_concurrent": MAX_CONCURRENT_POSITIONS,
        }

    def forecast_latest(self):
        """
        پیش‌بینی آینده بر اساس ATR + مدل + MTF Confluence.
        - has_active_signal: فقط اگر breakout در ۳ کندل اخیر باشد
        - strength_score: امتیاز ۰-۱۰۰ (ترکیب p_success، MTF، ATR، freshness)
        - mtf_details: جهت هر تایم‌فریم جداگانه
        """
        df_raw = self.fetch_latest_data(period="60d")
        if len(df_raw) < 500:
            return {"error": "insufficient data", "rows": len(df_raw)}

        df = build_extended_features_mtf_only(df_raw)
        if len(df) < 30:
            return {"error": "not enough warmup", "rows": len(df)}

        missing = [f for f in self.features if f not in df.columns]
        if missing:
            return {"error": "missing features", "n_missing": len(missing)}

        last = df.iloc[-1]
        ts = df.index[-1]
        price = float(last["close"])
        atr = float(last["atr_14"])
        atr_norm = float(last["atr_14_norm"])

        # ── primary direction ──
        df["primary_direction"] = self._primary_breakout(df)
        nz = df[df["primary_direction"] != 0]
        if len(nz) > 0:
            last_sig_idx = nz.index[-1]
            sig_dir = int(nz.iloc[-1]["primary_direction"])
            sig_age = int(len(df) - 1 - df.index.get_loc(last_sig_idx))
        else:
            sig_dir = 0
            sig_age = 999

        # ── فعال؟ ──
        has_active_signal = (sig_dir != 0 and sig_age <= 3)
        effective_dir = sig_dir if has_active_signal else 0

        # ── meta p_success (روی آخرین کندل) ──
        X_series = last[self.features]
        if X_series.isna().any():
            p_success = 0.5
        else:
            X = X_series.values.reshape(1, -1)
            p_success = float(self.model.predict(X)[0])

        # ── scenario probabilities ──
        if has_active_signal:
            p_tp = p_success
            p_sl = 1 - p_success
            p_timeout = 0.15
        else:
            p_tp = None
            p_sl = None
            p_timeout = None

        # ── MTF per-timeframe ──
        mtf_specs = [
            ("15m", "tf15_ret_1"),
            ("30m", "tf30_ret_1"),
            ("1h", "tf60_ret_1"),
            ("4h", "tf240_ret_1"),
        ]
        mtf_details = {}
        agree_count = 0
        available_count = 0

        for label, col in mtf_specs:
            if col not in df.columns:
                continue
            val = float(last[col])
            mdir = 1 if val > 0 else (-1 if val < 0 else 0)
            agrees = (has_active_signal and effective_dir != 0 and mdir == effective_dir)
            if has_active_signal and mdir != 0:
                available_count += 1
                if agrees:
                    agree_count += 1
            mtf_details[label] = {
                "ret": round(val, 6),
                "direction": mdir,
                "agrees": agrees,
            }

        confluence = (agree_count / available_count) if available_count > 0 else 0.5

        # ── regime ──
        atr_series = df["atr_14_norm"].tail(500)
        atr_pct = float((atr_series < atr_norm).mean())
        if atr_pct > 0.75:
            regime = "high_vol"
        elif atr_pct < 0.25:
            regime = "low_vol"
        else:
            regime = "normal"

        # ── ATR filter ──
        atr_ok = atr_norm >= MIN_ATR_NORM
        p_ok = p_success >= self.threshold

        # ── Strength score (0-100) ──
        if has_active_signal:
            s_p = min(100, p_success * 100)
            s_mtf = confluence * 100
            s_atr = 100 if atr_ok else min(100, (atr_norm / MIN_ATR_NORM) * 50)
            s_fresh = 100
        else:
            s_p = 0
            s_mtf = 0
            s_atr = 0
            s_fresh = 0

        strength_score = round(
            s_p * 0.45 + s_mtf * 0.30 + s_atr * 0.15 + s_fresh * 0.10
        )

        if not has_active_signal:
            strength_label = "بدون سیگنال"
            strength_color = "gray"
        elif strength_score >= 75:
            strength_label = "قوی"
            strength_color = "green"
        elif strength_score >= 55:
            strength_label = "متوسط"
            strength_color = "amber"
        elif strength_score >= 35:
            strength_label = "ضعیف"
            strength_color = "orange"
        else:
            strength_label = "خیلی ضعیف"
            strength_color = "red"

        # ── Forecast Cone ──
        horizon = self.horizon
        drift_per_bar = (effective_dir * 0.15 * atr) if has_active_signal else 0.0

        cone = []
        for k in range(0, horizon + 1):
            sig_k = atr * (k ** 0.5) if k > 0 else 0.0
            drift = drift_per_bar * k
            mid = price + drift
            cone.append({
                "step": k,
                "mid": round(mid, 5),
                "upper_1s": round(mid + sig_k, 5),
                "lower_1s": round(mid - sig_k, 5),
                "upper_2s": round(mid + 2 * sig_k, 5),
                "lower_2s": round(mid - 2 * sig_k, 5),
            })
        final = cone[-1]

        # ── Conflict warnings ──
        warnings = []
        if not has_active_signal:
            warnings.append({
                "type": "stale_signal",
                "text": f"سیگنال فعال نیست (آخرین breakout: {sig_age} کندل قبل)",
            })
        else:
            if not p_ok:
                warnings.append({
                    "type": "low_probability",
                    "text": f"p_success={p_success:.2f} کمتر از threshold ({self.threshold})",
                })
            if not atr_ok:
                warnings.append({
                    "type": "low_atr",
                    "text": f"ATR={atr_norm*10000:.2f} bps کمتر از فیلتر ({MIN_ATR_NORM*10000:.0f} bps)",
                })
            if confluence < 0.5:
                warnings.append({
                    "type": "mtf_conflict",
                    "text": f"MTF هم‌جهتی {round(confluence*100)}% — اکثر تایم‌فریم‌ها مخالف",
                })

        return {
            "timestamp": str(ts),
            "now": str(df.index[-1]),
            "price": round(price, 5),
            "atr": atr,
            "atr_bps": round(atr_norm * 10000, 2),
            "atr_percentile": round(atr_pct, 3),
            "atr_ok": atr_ok,
            "p_ok": p_ok,
            "regime": regime,
            "horizon_candles": horizon,
            "horizon_minutes": horizon * 5,

            # ── Active signal info ──
            "has_active_signal": has_active_signal,
            "signal_direction": effective_dir,
            "signal_action": ("LONG" if effective_dir == 1
                              else "SHORT" if effective_dir == -1 else None),
            "last_breakout_direction": sig_dir,
            "last_breakout_age": sig_age if sig_age < 999 else None,

            # ── probabilities ──
            "p_success": round(p_success, 4),
            "p_tp": round(p_tp, 4) if p_tp is not None else None,
            "p_sl": round(p_sl, 4) if p_sl is not None else None,
            "p_timeout": round(p_timeout, 4) if p_timeout is not None else None,

            # ── MTF ──
            "mtf_confluence": round(confluence, 2),
            "mtf_details": mtf_details,
            "mtf_available": available_count,

            # ── strength ──
            "strength_score": strength_score,
            "strength_label": strength_label,
            "strength_color": strength_color,

            # ── forecast ──
            "expected_high": final["upper_2s"],
            "expected_low": final["lower_2s"],
            "expected_mid": final["mid"],
            "cone": cone,

            # ── warnings ──
            "warnings": warnings,

            "threshold": self.threshold,
            "min_atr_norm": MIN_ATR_NORM,
            "note": (
                "Forecast is ATR-based statistical projection. "
                "Direction bias only when signal is active (age ≤ 3). "
                "NOT a guarantee of future price."
            ),
        }


class Predictor4h(Predictor):
    """4h predictor — فعلاً stub (مدل 4h موجود ولی edge ندارد)."""

    def predict_latest(self):
        return {
            "error": "4h predictor not implemented",
            "timeframe": "4h",
            "hint": "4h model exists (models/lgb_4h.pkl) but edge not verified",
        }

    def forecast_latest(self):
        return {"error": "4h forecast not implemented"}