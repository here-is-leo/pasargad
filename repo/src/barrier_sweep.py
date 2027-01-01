"""تست کانفیگ‌های مختلف barrier برای پیدا کردن تعریف هدف بهتر."""
import pandas as pd
import numpy as np
from pathlib import Path
from features import build_features
from labeling import triple_barrier_next_bar, attach_labels
from model import train_walk_forward, evaluate_oof, get_feature_cols


RAW_DIR = Path("data/raw")

CONFIGS = [
    {"name": "baseline_1_1_12",  "tp_mult": 1.0, "sl_mult": 1.0, "horizon": 12},
    {"name": "wide_2_2_18",      "tp_mult": 2.0, "sl_mult": 2.0, "horizon": 18},
    {"name": "wide_2_2_24",      "tp_mult": 2.0, "sl_mult": 2.0, "horizon": 24},
    {"name": "asym_2.5_1.5_18",  "tp_mult": 2.5, "sl_mult": 1.5, "horizon": 18},
    {"name": "asym_3_1.5_24",    "tp_mult": 3.0, "sl_mult": 1.5, "horizon": 24},
]


def run_one(df_features, cfg):
    name = cfg["name"]
    params = {k: v for k, v in cfg.items() if k != "name"}

    labels = triple_barrier_next_bar(df_features, **params)
    df = attach_labels(df_features, labels)

    total = len(df)
    ambig = int(df["label"].isna().sum())
    valid = df[df["label"].isin([0, 1, -1])]
    vc = valid["label"].value_counts(normalize=True)

    gap_stop = int(df["gap_through_stop"].sum())
    gap_tp = int(df["gap_through_tp"].sum())
    med_elapsed = valid.groupby("label")["elapsed_minutes"].median().to_dict()

    print(f"\n=== {name} ===")
    print(f"  ambiguous: {ambig} ({ambig/total*100:.2f}%)")
    print(f"  dist: -1={vc.get(-1, 0):.3f}, 0={vc.get(0, 0):.3f}, 1={vc.get(1, 0):.3f}")
    print(f"  gap_stop={gap_stop}, gap_tp={gap_tp}")
    print(f"  median elapsed: {med_elapsed}")

    feats = get_feature_cols(df)
    try:
        oof = train_walk_forward(df, feats, n_folds=5, embargo=60,
                                  lgb_params={"num_leaves": 7, "max_depth": 3})
        ev = evaluate_oof(oof)
        auc = ev["auc"]
        brier = ev["brier"]
        print(f"  AUC={auc:.4f}  Brier={brier:.4f}")
    except Exception as e:
        auc = None
        brier = None
        print(f"  model failed: {e}")

    return {
        "name": name,
        "tp": params["tp_mult"],
        "sl": params["sl_mult"],
        "H": params["horizon"],
        "ambig%": round(ambig/total*100, 2),
        "dist_-1": round(vc.get(-1, 0), 3),
        "dist_0": round(vc.get(0, 0), 3),
        "dist_1": round(vc.get(1, 0), 3),
        "gap_SL": gap_stop,
        "gap_TP": gap_tp,
        "AUC": auc,
        "Brier": brier,
    }


if __name__ == "__main__":
    df = pd.read_parquet(RAW_DIR / "eurusd_5m.parquet")
    df = build_features(df)

    rows = [run_one(df, cfg) for cfg in CONFIGS]

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))