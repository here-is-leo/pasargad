"""Tests for the Phase-3 ML dataset builder (src/price_action_ml.py).

Pins: label == (simulate_trade net_R > 0) including timeouts; feature
schema; per-side splits; and the mandatory leak test extended to the ML
feature set (features at decision time are invariant to future data).
"""
import numpy as np
import pandas as pd
import pytest

from price_action import build_components, generate_signals
from price_action_ml import (FEATURE_COLS, META_COLS, build_ml_dataset,
                             split_by_side)
from tests.test_price_action import _synth_1m


def _dataset(rng, days=25):
    df = _synth_1m(rng, days=days)
    signals, comp = generate_signals(df)
    ds = build_ml_dataset(signals, comp)
    return ds, comp, signals


def test_dataset_schema_and_label_semantics(rng):
    ds, comp, signals = _dataset(rng)
    if len(ds) == 0:
        pytest.skip("این seed سیگنالی تولید نکرد")
    for col in FEATURE_COLS + META_COLS + ["net_R", "y"]:
        assert col in ds.columns, f"missing column {col}"
    # برچسب = خالصِ مثبت معامله‌ی مجزا (شامل تایم‌اوت)
    assert (ds["y"] == (ds["net_R"] > 0).astype(int)).all()
    # تایم‌اوت‌ها تقریباً همیشه خالصِ منفی‌اند (هزینه) ⇒ برچسب ۰
    # (این فقط یک سنجه‌ی سازگاری است، نه ادعای مطلق)
    timeouts = ds[ds["net_R"] < 0]
    assert (timeouts["y"] == 0).all()
    # ستون‌های فیچر عددی‌اند
    assert ds[FEATURE_COLS].notna().mean().min() > 0.9


def test_split_by_side(rng):
    ds, comp, signals = _dataset(rng)
    if len(ds) == 0:
        pytest.skip("این seed سیگنالی تولید نکرد")
    long_ds, short_ds = split_by_side(ds)
    assert (long_ds["direction"] == 1).all()
    assert (short_ds["direction"] == -1).all()
    assert len(long_ds) + len(short_ds) == len(ds)


def test_features_invariant_to_truncation():
    """تست اجباری نشتی، روی مجموعه‌ی فیچر ML: فیچرهای لحظه‌ی تصمیم
    تحت حذف تمام داده‌ی بعد از t ناوردا.

    rng محلی و قطعی (مستقل از ترتیب مصارف rng نشست)؛ برش تا کندلِ
    ورودِ واقعی بعدی — برش ساده‌ی t+30min با گپ‌ها سیگنال را در فریم
    بریده اصلاً تولید نمی‌کند (آرتیفکت روش، نه نشت).
    """
    from tests.test_price_action import _trunc_for_entry
    rng = np.random.default_rng(9)
    df = _synth_1m(rng, days=30)
    signals, comp = generate_signals(df)
    if len(signals) == 0:
        pytest.skip("این seed سیگنالی تولید نکرد")
    ds = build_ml_dataset(signals, comp)
    sample = ds.sample(min(6, len(ds)), random_state=2)

    for row in sample.itertuples():
        trunc = _trunc_for_entry(df, comp, row.time)
        t_signals, t_comp = generate_signals(trunc)
        t_ds = build_ml_dataset(t_signals, t_comp)
        match = t_ds[t_ds["time"] == row.time]
        assert len(match) == 1, f"سیگنال {row.time} در برش نیست"
        m = match.iloc[0]
        # فقط فیچرها (و نه y): برچسب *طبق تعریف* از پنجره‌ی آینده‌ی معامله
        # می‌خواند — پوشش مرز train/val با purge/embargo انجام می‌شود،
        # نه با این تست. فیچرها باید کاملاً ناوردا باشند.
        for col in FEATURE_COLS:
            v1, v2 = getattr(row, col), m[col]
            assert v1 == v2 or (
                pd.isna(v1) and pd.isna(v2)), f"{col} در {row.time}: {v1} vs {v2}"


def test_cost_risk_feature_matches_config(rng):
    ds, comp, signals = _dataset(rng)
    if len(ds) == 0:
        pytest.skip("این seed سیگنالی تولید نکرد")
    from price_action import cost_pips_rt, CONFIG
    for row in ds.head(50).itertuples():
        # ساعتِ تعریف‌شده در فیچر = ساعت تصمیم (= شروع کندل ورود):
        # time + 15 دقیقه؛ نه ساعت شروعِ کندل سیگنال.
        hour = int((pd.Timestamp(row.time) + pd.Timedelta(minutes=15)).hour)
        expected_cost = cost_pips_rt(hour, 0, CONFIG)
        d_pips = abs(row.close - row.sl_level) * 1e4
        if d_pips > 0:
            assert row.cost_risk == pytest.approx(expected_cost / d_pips)


def test_zone_feature_sentinels(rng):
    """zone_dist_atr/zone_age_norm وقتی ناحیه‌ای نیست: صفر + پرچم ۰."""
    ds, comp, signals = _dataset(rng)
    if len(ds) == 0:
        pytest.skip("این seed سیگنالی تولید نکرد")
    inactive = ds[ds["zone_active"] == 0.0]
    if len(inactive):
        assert (inactive["zone_dist_atr"] == 0.0).all()
        assert (inactive["zone_age_norm"] == 0.0).all()
    active = ds[ds["zone_active"] == 1.0]
    if len(active):
        assert (active["zone_dist_atr"] > 0).all()
        assert (active["zone_age_norm"] >= 0).all()
        assert (active["zone_age_norm"] <= 1.0 + 1e-9).all()
