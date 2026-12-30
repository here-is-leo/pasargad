"""دانلود HistData از 2000 تا 2023 برای 4h."""
from histdata import download_hist_data as dl
from histdata.api import Platform as P, TimeFrame as TF
from pathlib import Path

OUT_DIR = Path("data/raw_hist_old")
OUT_DIR.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    for year in range(2000, 2024):
        try:
            dl(year=str(year), month=None, pair="eurusd",
               platform=P.GENERIC_ASCII, time_frame=TF.ONE_MINUTE,
               output_directory=str(OUT_DIR))
            print(f"ok {year}")
        except Exception as e:
            print(f"fail {year}: {e}")