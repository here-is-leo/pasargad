"""دانلود HistData: سال‌های گذشته month=None، سال جاری ماه‌به‌ماه.

تایم‌استامپ‌های ASCIIHistData به وقت EST ثابت (UTC-5 بدون DST) هستند و
دقیقاً یک‌بار، همین‌جا در لایه‌ی ingest به UTC تبدیل می‌شوند
(src/histdata_time.py). هیچ شیفت دیگری در هیچ مرحله‌ای نباید انجام شود.
"""
from histdata import download_hist_data as dl
from histdata.api import Platform as P, TimeFrame as TF
from pathlib import Path
import pandas as pd

from histdata_time import parse_histdata_timestamps

OUT_DIR = Path("data/raw_hist")


def dl_year(year):
    """سال کامل (فقط برای سال‌های گذشته)."""
    dl(year=str(year), month=None, pair="eurusd",
       platform=P.GENERIC_ASCII, time_frame=TF.ONE_MINUTE,
       output_directory=str(OUT_DIR))
    print(f"ok {year} (full year)")


def dl_month(year, month):
    """یک ماه (برای سال جاری)."""
    dl(year=str(year), month=str(month), pair="eurusd",
       platform=P.GENERIC_ASCII, time_frame=TF.ONE_MINUTE,
       output_directory=str(OUT_DIR))
    print(f"ok {year}-{month:02d}")


def _extract_zips(out_dir=OUT_DIR):
    """همه zip ها را extract می‌کند."""
    import zipfile
    zips = sorted(out_dir.glob("*.zip"))
    if not zips:
        print("no zip found!")
        return
    for z in zips:
        # اگر قبلاً extract شده، skip
        if any(out_dir.glob(f"*{z.stem.split('_')[-1]}*.csv")):
            print(f"  already extracted: {z.name}")
            continue
        print(f"  extracting {z.name}...")
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out_dir)
        except Exception as e:
            print(f"  fail {z.name}: {e}")


def resample_to_5m(out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) استخراج zip ها
    print("Extracting zip files...")
    _extract_zips(out_dir)

    # 2) پیدا کردن همه CSV
    csvs = sorted(out_dir.glob("DAT_ASCII_EURUSD_M1_*.csv"))
    if not csvs:
        print("no CSV found after extraction!")
        print("files in dir:", [p.name for p in out_dir.iterdir()][:20])
        return

    print(f"found {len(csvs)} CSV files")
    dfs = []
    for p in csvs:
        try:
            d = pd.read_csv(
                p, sep=";", header=None,
                names=["timestamp", "open", "high", "low", "close", "volume"],
            )
            # EST (UTC-5, no DST) → UTC: the single, idempotent conversion.
            d = d.set_index(parse_histdata_timestamps(d["timestamp"]))
            dfs.append(d)
            print(f"  loaded {p.name}: {len(d):,} rows")
        except Exception as e:
            print(f"  fail {p.name}: {e}")

    if not dfs:
        print("nothing loaded!")
        return

    full = pd.concat(dfs).sort_index()
    full = full[~full.index.duplicated(keep="first")]
    print(f"\ntotal 1m: {len(full):,} rows")
    print(f"range:    {full.index.min()} -> {full.index.max()}")

    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}
    for tf, rule in [(5, "5min"), (15, "15min")]:
        out = full.resample(rule, label="left", closed="left").agg(agg)
        out = out.dropna(how="all")
        out = out[out["high"] > out["low"]]
        path = out_dir / f"eurusd_{tf}m_hist.parquet"
        out.to_parquet(path)
        print(f"saved {len(out):,} rows -> {path.name}")

    # آمار پایانی
    print(f"\n=== Final stats ===")
    for tf in [5, 15]:
        p = out_dir / f"eurusd_{tf}m_hist.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            print(f"{tf}m: {len(d):,} rows, "
                  f"{d.index.min()} -> {d.index.max()}")

if __name__ == "__main__":
    # # 1) سال‌های گذشته — month=None
    # for year in [2024, 2025]:
    #     try:
    #         dl_year(year)
    #     except Exception as e:
    #         print(f"fail {year}: {e}")
    #
    # # 2) سال جاری (2026) — ماه‌به‌ماه، فقط ماه‌های کامل
    # for m in range(1, 12):          # ژانویه تا نوامبر ۲۰۲۶
    #     try:
    #         dl_month(2026, m)
    #     except Exception as e:
    #         print(f"fail 2026-{m:02d}: {e}")
    #
    # # 3) ادغام و resample
    resample_to_5m()