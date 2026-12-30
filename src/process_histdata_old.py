"""استخراج و resample داده‌های HistData 2000-2017 به 4h."""
import zipfile
import pandas as pd
from pathlib import Path

OUT_DIR = Path("data/raw_hist_old")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_all():
    zips = sorted(OUT_DIR.glob("*.zip"))
    print(f"found {len(zips)} zip files")
    for z in zips:
        # اگر CSV هم‌نام وجود دارد، skip
        csv_name = z.stem + ".csv"
        if (OUT_DIR / csv_name).exists():
            print(f"  skip {z.name} (already extracted)")
            continue
        print(f"  extracting {z.name}...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(OUT_DIR)


def load_all_csvs():
    csvs = sorted(OUT_DIR.glob("DAT_ASCII_EURUSD_M1_*.csv"))
    print(f"\nfound {len(csvs)} CSV files")
    dfs = []
    for p in csvs:
        try:
            d = pd.read_csv(
                p, sep=";", header=None,
                names=["timestamp", "open", "high", "low", "close", "volume"],
            )
            d["timestamp"] = pd.to_datetime(
                d["timestamp"], format="%Y%m%d %H%M%S", utc=True
            )
            dfs.append(d.set_index("timestamp"))
            print(f"  loaded {p.name}: {len(d):,} rows")
        except Exception as e:
            print(f"  FAIL {p.name}: {e}")

    if not dfs:
        raise RuntimeError("no CSV loaded")

    full = pd.concat(dfs).sort_index()
    full = full[~full.index.duplicated(keep="first")]
    return full


def main():
    extract_all()
    full = load_all_csvs()

    print(f"\ntotal 1m: {len(full):,} rows")
    print(f"raw range: {full.index.min()} -> {full.index.max()}")

    # HistData = EST (UTC-5, no DST) → +5h به UTC
    full.index = full.index + pd.Timedelta(hours=5)
    print(f"after UTC fix: {full.index.min()} -> {full.index.max()}")

    # resample به 4h
    agg = {"open": "first", "high": "max",
           "low": "min", "close": "last", "volume": "sum"}
    df_4h = full.resample("4h", label="left", closed="left").agg(agg).dropna()
    df_4h = df_4h[df_4h["high"] > df_4h["low"]].sort_index()

    path = OUT_DIR / "eurusd_4h_old.parquet"
    df_4h.to_parquet(path)
    print(f"\nsaved {len(df_4h):,} rows -> {path}")
    print(f"range: {df_4h.index.min()} -> {df_4h.index.max()}")


if __name__ == "__main__":
    main()