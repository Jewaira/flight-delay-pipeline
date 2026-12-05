"""Download one month of US flight on-time data from the Bureau of
Transportation Statistics (BTS).

Usage:
    python -m pipeline.download 2024 1        # January 2024 -> data/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import requests

BASE = ("https://transtats.bts.gov/PREZIP/"
        "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip")


def bts_url(year: int, month: int) -> str:
    if not 1 <= month <= 12:
        raise ValueError("month must be 1-12")
    return BASE.format(year=year, month=month)


def download_month(year: int, month: int, out_dir: str | Path = "data") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    url = bts_url(year, month)
    target = out_dir / url.rsplit("/", 1)[1]
    if target.exists() and target.stat().st_size > 0:
        return target                      # already downloaded: skip
    tmp = target.with_suffix(".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    tmp.rename(target)                     # only appears once complete
    return target


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("year", type=int)
    p.add_argument("month", type=int)
    p.add_argument("--out", default="data")
    a = p.parse_args()
    print(download_month(a.year, a.month, a.out))


if __name__ == "__main__":
    main()
