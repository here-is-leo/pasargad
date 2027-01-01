"""بارگذاری مدل و پیش‌بینی — 5m + 4h + forecast cone."""
import pickle
import time
import numpy as np
import pandas as pd
from pathlib import Path
import yfinance as yf

from sys import path as syspath
# Append (never insert) the src/ directory so bare src-module imports
# (risk, features, labeling, ...) resolve, while server-local modules
# (settings, storage) keep priority. Inserting at position 0 previously
# let src/config.py shadow server/config.py. This MUST run before the
# src imports below — under `cd server && uvicorn app:app` only the
# server directory is on sys.path.
syspath.append(str(Path(__file__).parent.parent / "src"))

from settings import (ACCOUNT_BALANCE_USD, RISK_PERCENT_PER_TRADE,
                      LEVERAGE, MAX_CONCURRENT_POSITIONS, DEFAULT_PAIR)
from risk import calculate_position, max_concurrent_positions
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
        """سیگنال برای آخرین کندل کامل‌شده — تابعی خالص (بدون تغییر state).

        مطابق منطق آموزش/برچسب‌زنی: سیگنال کندل i ورودش در open کندل
        i+1 است؛ پس فقط breakout روی «آخرین کندل کامل‌شده» (age=0)
        قابل صدور است. سیگنال قدیمی‌تر صرفاً جهت ثبت گزارش برگردانده
        می‌شود و هرگز fire نمی‌شود (سیگنال قدیمی = قیمت ورودِ گذشته).
        """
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
        now_ts = df.index[-1]
        last_close = float(df["close"].iloc[-1])
        if len(candidate) == 0:
            return {"timestamp": str(now_ts), "signal": None,
                    "reason": "no breakout signal",
                    "last_close": last_close}

        sig = candidate.iloc[-1]
        ts = candidate.index[-1]
        age = int(len(df) - 1 - df.index.get_loc(ts))
        direction = int(sig["primary_direction"])
        action = "LONG" if direction == 1 else "SHORT"

        # A breakout older than the last completed candle is NOT
        # actionable: its entry (next-bar open) is already in the past.
        # Report it for the record — never with an entry/TP/SL price.
        if age > 0:
            return {"timeframe": "5m",
                    "timestamp": str(ts), "now": str(now_ts),
                    "action": action, "direction": direction,
                    "signal": None, "p_success": None,
                    "fire": False,
                    "reason": f"stale_signal (age={age} candles)",
                    "last_close": last_close,
                    "age_candles": age}

        X_series = sig[self.features]
        if X_series.isna().any():
            return {"error": "NaN in features",
                    "n_nan": int(X_series.isna().sum())}

        X = X_series.values.reshape(1, -1)
        p_success = float(self.model.predict(X)[0])

        atr = float(sig["atr_14"])
        atr_norm = float(sig["atr_14_norm"])
        # With age == 0 the signal candle IS the last completed candle;
        # its close is the best observable proxy for the next bar's open
        # (the documented entry convention in training/labeling).
        entry = float(sig["close"])
        tp_price = entry + direction * self.tp_mult * atr
        sl_price = entry - direction * self.sl_mult * atr

        # Pure decision: dedup of LOGGED rows is the storage layer's job
        # (unique index on signal_time + action), not the predictor's.
        if atr_norm < MIN_ATR_NORM:
            fire = False
            reason = f"atr_too_small ({atr_norm*10000:.2f} bps)"
        elif p_success < self.threshold:
            fire = False
            reason = "below_threshold"
        else:
            fire = True
            reason = "signal"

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
        پیش‌بینی توصیفی بر اساس ATR + مدل + MTF Confluence.

        همان تعریف «سیگنال فعال» که در predict_latest استفاده می‌شود:
        breakout روی آخرین کندل کامل‌شده (age == 0) — یک کندل، یک منطق.
        احتمال مدل (p_success) روی همان کندل محاسبه می‌شود. هیچ احتمال
        دست‌سازی گزارش نمی‌شود: p_sl = 1 - p و p_timeout = 0.15 حذف
        شده‌اند؛ مدل فقط احتمال TP-قبل از-SL در میان برچسب‌های حل‌شده
        را تخمین می‌دهد. مخروط نیز گسترش ATR×√n حول قیمت فعلی است،
        بدون هیچ drift جهت‌دار.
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

        # ── فعال؟ همان تعریف واحد predict_latest: age == 0 ──
        has_active_signal = (sig_dir != 0 and sig_age == 0)
        effective_dir = sig_dir if has_active_signal else 0

        # ── meta p_success: روی آخرین کندل کامل‌شده ──
        # (وقتی سیگنال فعال باشد، همان کندلِ سیگنال است — یک منطق واحد)
        X_series = last[self.features]
        if X_series.isna().any():
            p_success = None
        else:
            X = X_series.values.reshape(1, -1)
            p_success = float(self.model.predict(X)[0])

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
        p_ok = (p_success is not None and p_success >= self.threshold)

        # ── Strength score (0-100) ──
        if has_active_signal:
            s_p = min(100, (p_success or 0.0) * 100)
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

        # ── Forecast Cone: ATR × √n حول قیمت فعلی، بدون drift ──
        horizon = self.horizon

        cone = []
        for k in range(0, horizon + 1):
            sig_k = atr * (k ** 0.5) if k > 0 else 0.0
            mid = price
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
            if sig_age < 999:
                text = f"سیگنال فعال نیست (آخرین breakout: {sig_age} کندل قبل — قابل اجرا نیست)"
            else:
                text = "سیگنال فعال نیست (breakoutی در داده‌ی اخیر ثبت نشده)"
            warnings.append({"type": "stale_signal", "text": text})
        else:
            if not p_ok:
                warnings.append({
                    "type": "low_probability",
                    "text": (f"p_success={p_success:.2f} کمتر از threshold ({self.threshold})"
                             if p_success is not None else "p_success محاسبه نشد (NaN در فیچرها)"),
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

            # ── model estimate ──
            # p_success: برآورد P(TP قبل از SL) در میان برچسب‌های حل‌شده؛
            # timeout و ابهام از هدف آموزش حذف شده‌اند و برای آن‌ها
            # هیچ احتمال دست‌سازی گزارش نمی‌شود.
            "p_success": round(p_success, 4) if p_success is not None else None,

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
                "ATR-based statistical projection around the current price; "
                "no directional drift is applied. p_success is the model's "
                "P(TP before SL) among resolved training labels only. "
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