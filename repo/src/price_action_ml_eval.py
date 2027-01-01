"""ارزیابی فیلتر ML روی سیگنال‌های Price Action (مرحله ۳) — طبق §۵ و §۷.

پروتکل (p3-protocol در experiments.csv — قبل از هر اجرا ثابت شده):
- داده: dev = 2000-2023؛ OOF از 2004 (اولین train ≈ ۳.۵ سال) تا 2023،
  در ۵ بلوک اعتبارسنجیِ ۴ ساله: [2004,2008), [2008,2012), [2012,2016),
  [2016,2020), [2020,2024). train = کل داده‌ی قبل از بلوک منهای purge
  ۲۴ ساعته (افق برچسب ≤ ۱۲h + گپ‌بسته‌شدن).
- مدل‌ها جدا برای Long و Short؛ اول logistic regression (با median-impute
  + standardize)، بعد LightGBM کم‌عمق (پارامترهای پیش‌فرض مخزن؛ بدون
  تنظیم). انتخاب مدل و آستانه فقط داخل train: inner-val = آخرین ۲۰٪
  بازه‌ی زمانیِ train؛ آستانه از {0.50,0.55,0.60,0.65,0.70} با حداکثر
  میانگین R خالص بک‌تست ترتیبیِ inner-val، مشروط به n≥100.
- اقتصاد OOF: بک‌تست ترتیبی سیگنال‌های فیلترشده (اجتماع دو طرف) روی
  2004-2023 در برابر پایه (همه‌ی سیگنال‌ها، همان دوره).
- قاعده‌ی نگه‌داشتن (پیش‌ثبت): مدل فقط اگر در «هر دو نیمه‌ی OOF»
  (2004-2011 و 2012-2023) هم PF خالص و هم میانگین R را از پایه بهبود
  دهد نگه داشته می‌شود (با n≥100 در هر نیمه)؛ تنها در آن صورت تست
  یک‌باره‌ی 2024-2026 با معیارهای §۹ اجرا می‌شود.
- گزارش: AUC هر fold، calibration و Brier، اهمیت و پایداری فیچرها.

اجرا:
    python src/price_action_ml_eval.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from backtest import profit_factor
from price_action import CONFIG, backtest_trades, generate_signals
from price_action import load_1m_from_zips
from price_action_ml import FEATURE_COLS, build_ml_dataset, split_by_side

RAW_OLD = Path("data/raw_hist_old")
RAW_NEW = Path("data/raw_hist")
PROCESSED = Path("data/processed")

OOF_START = pd.Timestamp("2004-01-01", tz="UTC")
VAL_BLOCKS = [("2004-01-01", "2008-01-01"),
              ("2008-01-01", "2012-01-01"),
              ("2012-01-01", "2016-01-01"),
              ("2016-01-01", "2020-01-01"),
              ("2020-01-01", "2024-01-01")]
HALVES = [("2004-01-01", "2012-01-01"), ("2012-01-01", "2024-01-01")]
PURGE = pd.Timedelta(hours=24)
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]
INNER_FRAC = 0.20
MIN_INNER_TRADES = 100

LGB_PARAMS = {"objective": "binary", "metric": "auc",
              "learning_rate": 0.02, "num_leaves": 7, "max_depth": 3,
              "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.7, "reg_lambda": 5.0, "reg_alpha": 1.0,
              "n_jobs": -1, "verbose": -1, "seed": 42}


def _signals_view(ml_rows: pd.DataFrame) -> pd.DataFrame:
    """تبدیل ردیف‌های دیتاست ML به قالب موردنیاز simulate/backtest."""
    out = ml_rows.rename(columns={"is_pin_raw": "is_pin",
                                  "is_engulf_raw": "is_engulf"})
    return out.sort_values("time").reset_index(drop=True)


def _metrics(trades):
    if len(trades) == 0:
        return {"n": 0, "pf": np.nan, "win": np.nan, "meanR": np.nan}
    net = trades["net_R"]
    return {"n": len(trades), "pf": profit_factor(net),
            "win": float((net > 0).mean()), "meanR": float(net.mean())}


def _fmt(m):
    if m["n"] == 0:
        return "n=0"
    return (f"n={m['n']:>5}  PF={m['pf']:>6.3f}  win={m['win']:.3f}  "
            f"meanR={m['meanR']:+.4f}")


def _fit_logistic(X, y):
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(X, y)
    return ("logistic", lambda Xv: pipe.predict_proba(Xv)[:, 1])


def _fit_lgbm(X, y):
    model = lgb.train(LGB_PARAMS, lgb.Dataset(X, label=y),
                      num_boost_round=300)
    return ("lgbm", lambda Xv: model.predict(Xv), model)


def select_on_inner(name, probs, inner_rows, comp):
    """انتخاب آستانه روی inner-val: حداکثر میانگین R با n≥100."""
    tmp = inner_rows.copy()
    tmp["p"] = probs
    best = None
    for thr in THRESHOLDS:
        filt = _signals_view(tmp[tmp["p"] >= thr])
        m = _metrics(backtest_trades(filt, comp))
        if m["n"] >= MIN_INNER_TRADES:
            if best is None or m["meanR"] > best[1]["meanR"]:
                best = (thr, m)
    return best


def main():
    print("بارگذاری 1m سال‌های 2000-2023 ...")
    df1m = load_1m_from_zips(RAW_OLD)
    print(f"ردیف 1m: {len(df1m):,}  ({df1m.index.min()} -> {df1m.index.max()})")
    signals, comp = generate_signals(df1m, CONFIG)
    print(f"سیگنال‌ها: {len(signals):,}")
    ds = build_ml_dataset(signals, comp)
    print(f"دیتاست ML: {len(ds):,} ردیف، {len(FEATURE_COLS)} فیچر")
    long_ds, short_ds = split_by_side(ds)
    print(f"Long: {len(long_ds):,} · Short: {len(short_ds):,}")

    oof_rows = []          # ردیف‌های val با p مدل انتخابی
    fold_log = []
    for (vs, ve) in VAL_BLOCKS:
        vs_t = pd.Timestamp(vs, tz="UTC")
        ve_t = pd.Timestamp(ve, tz="UTC")
        train_end = vs_t - PURGE
        print(f"\n{'=' * 76}\nFold: val {vs} -> {ve}\n{'=' * 76}")
        for side_name, side_ds in [("long", long_ds), ("short", short_ds)]:
            t = pd.to_datetime(side_ds["time"]).dt.tz_localize("UTC")
            train = side_ds[t < train_end]
            val = side_ds[(t >= vs_t) & (t < ve_t)]
            if len(train) < 500 or len(val) < 100:
                print(f"  [{side_name}] train={len(train):,} val={len(val):,} → skip")
                continue
            tt = pd.to_datetime(train["time"]).dt.tz_localize("UTC")
            span = (tt.max() - tt.min()).total_seconds()
            inner_lo = tt.min() + pd.Timedelta(seconds=span * (1 - INNER_FRAC))
            inner_mask = tt >= inner_lo
            inner_train, inner_val = train[~inner_mask], train[inner_mask]

            # آموزش دو مدل روی inner-train
            Xtr, ytr = inner_train[FEATURE_COLS], inner_train["y"].values
            cands = []
            nm, predict = _fit_logistic(Xtr, ytr)
            cands.append((nm, predict, select_on_inner(
                nm, predict(inner_val[FEATURE_COLS]), inner_val, comp)))
            nm2, predict2, mdl = _fit_lgbm(Xtr, ytr)
            cands.append((nm2, predict2, select_on_inner(
                nm2, predict2(inner_val[FEATURE_COLS]), inner_val, comp)))

            # بهترین نامزد: (model, threshold)
            eligible = [(nm_, pr_, sel) for nm_, pr_, sel in cands if sel]
            if not eligible:
                print(f"  [{side_name}] هیچ (model,thr) واجدی روی inner-val")
                continue
            best_nm, best_pr, (best_thr, best_inner) = max(
                eligible, key=lambda c: c[2][1]["meanR"])

            # اعتبارسنجی فریز‌شده روی val
            p_val = best_pr(val[FEATURE_COLS])
            auc = roc_auc_score(val["y"], p_val) if val["y"].nunique() > 1 else np.nan
            val_out = val.copy()
            val_out["p"] = p_val
            val_out["fold_model"] = best_nm
            val_out["fold_thr"] = best_thr
            oof_rows.append(val_out)
            fold_log.append({
                "fold": vs[:4], "side": side_name, "model": best_nm,
                "thr": best_thr, "n_train": len(train), "n_val": len(val),
                "val_prevalence": float(val["y"].mean()), "val_auc": auc,
                "inner_meanR": best_inner["meanR"],
            })
            print(f"  [{side_name}] model={best_nm:<8} thr={best_thr:.2f}  "
                  f"train={len(train):,} inner={len(inner_val):,} "
                  f"val={len(val):,}  AUC={auc:.4f}  "
                  f"inner meanR={best_inner['meanR']:+.4f} (n={best_inner['n']})")

    if not oof_rows:
        print("\nهیچ fold واجدی تولید نشد.")
        return
    oof = pd.concat(oof_rows, ignore_index=True)
    folds_df = pd.DataFrame(fold_log)
    print(f"\n{'=' * 76}\nخلاصه‌ی foldها\n{'=' * 76}")
    print(folds_df.to_string(index=False))

    # ── اقتصاد OOF: فیلترشده در برابر پایه ──
    print(f"\n{'=' * 76}\nاقتصاد OOF (2004-2023) — فیلتر ML در برابر همه‌ی سیگنال‌ها\n{'=' * 76}")
    ml_filt_rows = oof[oof["p"] >= oof["fold_thr"]]
    ml_trades = backtest_trades(_signals_view(ml_filt_rows), comp)
    t_all = pd.to_datetime(ds["time"]).dt.tz_localize("UTC")
    base_rows = ds[(t_all >= OOF_START) & (t_all < pd.Timestamp("2024-01-01", tz="UTC"))]
    base_trades = backtest_trades(_signals_view(base_rows), comp)

    print(f"ML-فیلترشده:  {_fmt(_metrics(ml_trades))}")
    print(f"پایه (همه):   {_fmt(_metrics(base_trades))}")

    verdicts = []
    for (hs, he) in HALVES:
        hs_t, he_t = pd.Timestamp(hs, tz="UTC"), pd.Timestamp(he, tz="UTC")
        tm = pd.to_datetime(ml_filt_rows["time"]).dt.tz_localize("UTC")
        tb = pd.to_datetime(base_rows["time"]).dt.tz_localize("UTC")
        m_tr = backtest_trades(_signals_view(ml_filt_rows[(tm >= hs_t) & (tm < he_t)]), comp)
        b_tr = backtest_trades(_signals_view(base_rows[(tb >= hs_t) & (tb < he_t)]), comp)
        mm, bm = _metrics(m_tr), _metrics(b_tr)
        ok = (mm["n"] >= 100 and bm["n"] >= 100
              and mm["pf"] > bm["pf"] and mm["meanR"] > bm["meanR"])
        verdicts.append(ok)
        print(f"نیمه {hs[:4]}-{he[:4]}:  ML: {_fmt(mm)}")
        print(f"                پایه: {_fmt(bm)}   بهبود={'بله' if ok else 'خیر'}")

    kept = all(verdicts)
    print(f"\n>>> قاعده‌ی نگه‌داشتن (پیش‌ثبت): {'نگه داشته می‌شود' if kept else 'رد — مدل بهتر از قانون خام نیست'}")

    # ── calibration و Brier ──
    print(f"\n{'=' * 76}\nCalibration روی OOF (ده بین هم‌اندازه)\n{'=' * 76}")
    for side_name in ("long", "short"):
        sub = oof[oof["direction"] == (1 if side_name == "long" else -1)]
        if len(sub) < 200:
            continue
        sub = sub.sort_values("p")
        bins = np.array_split(np.arange(len(sub)), 10)
        print(f"[{side_name}]  Brier={brier_score_loss(sub['y'], sub['p']):.4f}  "
              f"AUC={roc_auc_score(sub['y'], sub['p']):.4f}")
        for b in bins:
            chunk = sub.iloc[b]
            print(f"   p=[{chunk['p'].min():.3f},{chunk['p'].max():.3f}]  "
                  f"actual={chunk['y'].mean():.3f}  n={len(chunk):,}")

    # ── اهمیت و پایداری فیچرها (LGBM؛ بازآموزی روی train هر fold برای گزارش) ──
    print(f"\n{'=' * 76}\nاهمیت فیچرها (LGBM gain) به‌ازای fold — طرف long\n{'=' * 76}")
    tops = []
    for (vs, ve) in VAL_BLOCKS:
        vs_t = pd.Timestamp(vs, tz="UTC")
        train_end = vs_t - PURGE
        t = pd.to_datetime(long_ds["time"]).dt.tz_localize("UTC")
        train = long_ds[t < train_end]
        if len(train) < 500:
            continue
        mdl = lgb.train(LGB_PARAMS, lgb.Dataset(train[FEATURE_COLS],
                                                label=train["y"].values),
                        num_boost_round=300)
        imp = pd.Series(mdl.feature_importance("gain"), index=FEATURE_COLS)
        top5 = list(imp.sort_values(ascending=False).head(5).index)
        tops.append(set(top5))
        print(f"fold {vs[:4]}: {top5}")
    if len(tops) >= 3:
        from collections import Counter
        cnt = Counter(f for s in tops for f in s)
        stable = [f for f, c in cnt.items() if c >= max(2, len(tops) - 1)]
        print(f"پایدار در تقریباً همه‌ی foldها: {sorted(stable)}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(PROCESSED / "p3_oof.parquet")
    ml_trades.to_parquet(PROCESSED / "p3_ml_trades.parquet")
    folds_df.to_csv(PROCESSED / "p3_folds.csv", index=False)
    print(f"\nذخیره: p3_oof.parquet، p3_ml_trades.parquet، p3_folds.csv")


def _fit_final_side(side_ds, comp):
    """همان رویه‌ی منجمد foldها روی کل dev: آموزش روی inner-train،
    انتخاب (model, thr) روی inner-val = ۲۰٪ آخرِ بازه‌ی dev.

    خروجی: (predict_fn, thr, model_name) یا None اگر هیچ ترکیب واجدی نباشد.
    """
    t = pd.to_datetime(side_ds["time"]).dt.tz_localize("UTC")
    span = (t.max() - t.min()).total_seconds()
    inner_lo = t.min() + pd.Timedelta(seconds=span * (1 - INNER_FRAC))
    inner_mask = t >= inner_lo
    inner_train, inner_val = side_ds[~inner_mask], side_ds[inner_mask]
    if len(inner_train) < 500 or len(inner_val) < 100:
        return None
    Xtr, ytr = inner_train[FEATURE_COLS], inner_train["y"].values

    cands = []
    nm, predict = _fit_logistic(Xtr, ytr)
    sel = select_on_inner(nm, predict(inner_val[FEATURE_COLS]), inner_val, comp)
    if sel:
        cands.append((nm, predict, sel))
    nm2, predict2, _mdl = _fit_lgbm(Xtr, ytr)
    sel2 = select_on_inner(nm2, predict2(inner_val[FEATURE_COLS]), inner_val, comp)
    if sel2:
        cands.append((nm2, predict2, sel2))
    if not cands:
        return None
    best_nm, best_pr, (best_thr, best_inner) = max(
        cands, key=lambda c: c[2][1]["meanR"])
    print(f"  [final] model={best_nm:<8} thr={best_thr:.2f}  "
          f"train={len(inner_train):,} inner={len(inner_val):,}  "
          f"inner meanR={best_inner['meanR']:+.4f} (n={best_inner['n']})")
    return best_pr, best_thr, best_nm


def main_final():
    """تست یک‌باره‌ی پیش‌ثبت‌شده: 2024-01-01..2026-11-13 با معیارهای §۹.

    مدل نهایی با همان رویه‌ی OOF روی کل dev ساخته می‌شود؛ اگر هیچ
    (model, thr) واجدی نباشد، استراتژی روی دوره‌ی تست غیرفعال است.
    """
    print("بارگذاری 1m سال‌های 2000-2023 (dev) ...")
    df_dev = load_1m_from_zips(RAW_OLD)
    dev_signals, comp_dev = generate_signals(df_dev, CONFIG)
    dev_ds = build_ml_dataset(dev_signals, comp_dev)
    long_dev, short_dev = split_by_side(dev_ds)
    print(f"dev: {len(dev_ds):,} سیگنال (long {len(long_dev):,} / short {len(short_dev):,})")

    print("ساخت مدل نهایی (رویه‌ی منجمد؛ inner = ۲۰٪ آخر dev):")
    finals = {}
    for side_name, side_ds in [("long", long_dev), ("short", short_dev)]:
        res = _fit_final_side(side_ds, comp_dev)
        if res is None:
            print(f"  [{side_name}] هیچ (model,thr) واجدی — این طرف غیرفعال")
        finals[side_name] = res

    print("\nبارگذاری 1m سال‌های 2024-2026 (تست یک‌باره) ...")
    df_test = load_1m_from_zips(RAW_NEW)
    test_signals, comp_test = generate_signals(df_test, CONFIG)
    test_ds = build_ml_dataset(test_signals, comp_test)
    print(f"سیگنال‌های تست: {len(test_ds):,}")

    keep_rows = []
    for side_name, res in finals.items():
        if res is None:
            continue
        predict, thr, _nm = res
        sub = test_ds[test_ds["direction"] == (1 if side_name == "long" else -1)]
        sub = sub.copy()
        sub["p"] = predict(sub[FEATURE_COLS])
        keep_rows.append(sub[sub["p"] >= thr])
    if not keep_rows:
        print("\n>>> هیچ مدلی واجد نشد ⇒ استراتژی روی 2024-2026 غیرفعال؛ "
              "معیار §۹ (n≥300) برآورده نمی‌شود ⇒ مزیتی تأیید نشد.")
        return
    kept = pd.concat(keep_rows, ignore_index=True)
    trades = backtest_trades(_signals_view(kept), comp_test)
    m = _metrics(trades)
    print(f"\n{'=' * 76}\nتست یک‌باره 2024-01-01..2026-11-13 — ML-فیلترشده\n{'=' * 76}")
    print(_fmt(m))

    # معیارهای §۹
    checks = {}
    checks["n>=300"] = m["n"] >= 300
    checks["PF>=1.15"] = (not np.isnan(m["pf"])) and m["pf"] >= 1.15
    from price_action_eval import block_bootstrap_pf, max_drawdown_R, per_year
    bs = block_bootstrap_pf(trades)
    if "error" not in bs:
        checks["CI90_lower>1"] = bs["ci_low_5"] > 1.0
        print(f"بوت‌استرپ بلوکی روزانه: PF={bs['pf_point']:.3f} "
              f"CI90=[{bs['ci_low_5']:.3f}, {bs['ci_high_95']:.3f}] "
              f"P(PF>1)={bs['p_pf_gt_1']:.2%}")
    py = per_year(trades)
    print("تفکیک سالانه:")
    print(py.to_string(index=False))
    checks["profit_most_years"] = (py["sumR"] > 0).mean() >= 0.5 if len(py) else False
    print(f"maxDD (ریسک ۱٪): {max_drawdown_R(trades) * 100:.2f}%")
    print("\nمعیارهای §۹:")
    for k, v in checks.items():
        print(f"  {k:<18} {'✓' if v else '✗'}")
    verdict = all(checks.values())
    print(f"\n>>> نتیجه‌ی تست یک‌باره: "
          f"{'مزیتی تأیید نشد' if not verdict else 'معیارها برآورده شد (نیازمند بازبینی مستقل)'}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    trades.to_parquet(PROCESSED / "p3_final_trades.parquet")
    kept.to_parquet(PROCESSED / "p3_final_signals.parquet")
    print(f"ذخیره: p3_final_trades.parquet، p3_final_signals.parquet")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode == "dev":
        main()
    elif mode == "final":
        main_final()
    else:
        raise SystemExit("usage: price_action_ml_eval.py [dev|final]")
