"""End-to-end meta-labeling pipeline."""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

import config
from features_v2 import build_extended_features, select_features_v2
from labeling import triple_barrier_next_bar, attach_labels
from calendar_filter import filter_calendar
from primary_signals import PRIMARIES
from meta_model import build_meta_target, train_meta_walk_forward, labeled_auc
from backtest import sweep_thresholds
from bootstrap import block_bootstrap_auc, block_bootstrap_trades


def run_primary(df, primary_name, primary_fn):
    print(f"\n{'='*72}\nPRIMARY: {primary_name}\n{'='*72}")

    df = df.copy()
    df["primary_direction"] = primary_fn(df)
    signal_rate = (df["primary_direction"] != 0).mean()
    print(f"signal rate: {signal_rate:.2%}")

    df = build_meta_target(df)
    print(f"meta sample: {df['meta_target'].notna().sum():,}, "
          f"success_rate: {df['meta_target'].mean():.3f}")

    feats = select_features_v2(df)
    exclude = {"primary_direction", "meta_target", "meta_p", "fold"}
    feats = [c for c in feats if c not in exclude]

    oof = train_meta_walk_forward(
        df, feats, n_folds=config.N_FOLDS, embargo=config.EMBARGO,
    )

    auc = labeled_auc(oof)
    print(f"\nmeta OOF AUC: {auc:.4f}")

    bs_auc = block_bootstrap_auc(oof)
    if "error" not in bs_auc:
        print(f"bootstrap AUC: mean={bs_auc['auc_mean']:.4f} "
              f"CI=[{bs_auc['ci_low_5']:.4f}, {bs_auc['ci_high_95']:.4f}] "
              f"p(AUC>0.5)={bs_auc['p_auc_gt_0.5']:.2%}")
    else:
        print(f"bootstrap AUC failed: {bs_auc}")

    print("\n--- threshold sweep ---")
    res = sweep_thresholds(oof)
    print(res[["threshold", "n_trades", "win_rate",
               "gross_avg", "net_avg", "profit_factor"]].to_string(index=False))

    return oof, res, auc


def safe_bootstrap_trades(oof, threshold):
    """Wrapper امن برای block_bootstrap_trades."""
    try:
        bt = block_bootstrap_trades(oof, threshold=threshold)
    except Exception as e:
        return {"error": str(e)}
    if bt is None:
        return {"error": "returned None"}
    return bt


def main():
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    print("Loading EURUSD 5m...")
    df_5m = pd.read_parquet(config.EURUSD_FILE)

    print("Building extended features...")
    df = build_extended_features(df_5m, raw_dir=config.DATA_RAW)
    print(f"after features: {len(df):,} rows, {df.shape[1]} cols")

    print("\nCalendar filter (remove Thanksgiving/Christmas)...")
    df = filter_calendar(df, exclude_holidays=True, exclude_nfp=False)

    print("\nLabeling...")
    labels = triple_barrier_next_bar(
        df, horizon=config.LABEL_HORIZON,
        tp_mult=config.LABEL_TP, sl_mult=config.LABEL_SL,
    )
    df = attach_labels(df, labels)

    results = {}
    for name, fn in PRIMARIES.items():
        try:
            oof, res, auc = run_primary(df, name, fn)
            results[name] = {"auc": auc, "backtest": res}
            oof.to_parquet(
                config.DATA_PROCESSED / f"oof_meta_{name}.parquet"
            )

            # bootstrap trades روی بهترین threshold
            if res["net_avg"].notna().any():
                best_row = res.loc[res["net_avg"].idxmax()]
                if best_row["n_trades"] > 0:
                    bt = safe_bootstrap_trades(
                        oof, threshold=float(best_row["threshold"])
                    )
                    if "error" in bt:
                        print(f"\nbootstrap trades: {bt}")
                    else:
                        pf_ci = bt.get("pf_ci", (np.nan, np.nan))
                        print(
                            f"\nbootstrap trades "
                            f"({bt.get('method', '?')}, "
                            f"n={bt.get('n_trades', '?')}, "
                            f"n_dates={bt.get('n_dates', '?')}): "
                            f"PF={bt.get('pf_mean', np.nan):.3f} "
                            f"CI_PF=[{pf_ci[0]:.3f}, {pf_ci[1]:.3f}] "
                            f"p(PF>1)={bt.get('p_pf_gt_1', np.nan):.2%}"
                        )
        except Exception as e:
            print(f"ERROR {name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)
    for name, r in results.items():
        print(f"\n{name}: meta_AUC={r['auc']:.4f}")
        if len(r["backtest"]) == 0 or r["backtest"]["net_avg"].isna().all():
            print("  no valid backtest rows")
            continue
        best = r["backtest"].loc[r["backtest"]["net_avg"].idxmax()]
        if best["n_trades"] > 0:
            print(f"  best_thr={best['threshold']:.2f}, "
                  f"n={best['n_trades']:.0f}, "
                  f"win={best['win_rate']:.3f}, "
                  f"gross={best['gross_avg']:+.6f}, "
                  f"net={best['net_avg']:+.6f}, "
                  f"PF={best['profit_factor']:.3f}")


if __name__ == "__main__":
    main()