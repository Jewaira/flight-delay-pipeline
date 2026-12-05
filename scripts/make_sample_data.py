"""Generate SYNTHETIC flight data in the exact BTS file format.

This is only for tests, CI and trying the pipeline offline. The numbers
are made up (with realistic patterns: evening flights and busy hubs are
later, winter and summer storms add delay), so never report results
from this data. Real results come from the BTS files.

Usage:
    python scripts/make_sample_data.py 2024 1 --rows 20000
"""
from __future__ import annotations

import argparse
import calendar
from pathlib import Path

import numpy as np
import pandas as pd

AIRLINES = {"AA": 1.10, "DL": 0.85, "UA": 1.05, "WN": 1.00, "B6": 1.30, "AS": 0.80}
AIRPORTS = {  # code: (city, hub congestion factor)
    "ATL": ("Atlanta, GA", 1.1), "ORD": ("Chicago, IL", 1.3), "DFW": ("Dallas/Fort Worth, TX", 1.1),
    "DEN": ("Denver, CO", 1.1), "JFK": ("New York, NY", 1.3), "LAX": ("Los Angeles, CA", 1.0),
    "SFO": ("San Francisco, CA", 1.2), "SEA": ("Seattle, WA", 0.9), "MIA": ("Miami, FL", 1.1),
    "BOS": ("Boston, MA", 1.1), "PHX": ("Phoenix, AZ", 0.8), "LAS": ("Las Vegas, NV", 0.9),
}
SEASON = {1: 1.2, 2: 1.1, 3: 1.0, 4: 0.9, 5: 1.0, 6: 1.3, 7: 1.35, 8: 1.2, 9: 0.8, 10: 0.8, 11: 0.9, 12: 1.25}


def hhmm(minutes: np.ndarray) -> np.ndarray:
    m = np.mod(minutes, 1440)
    return (m // 60) * 100 + m % 60


def make_month(year: int, month: int, rows: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + year * 100 + month)
    days = calendar.monthrange(year, month)[1]
    codes = list(AIRPORTS)

    day = rng.integers(1, days + 1, rows)
    dates = pd.to_datetime({"year": year, "month": month, "day": day})
    airline = rng.choice(list(AIRLINES), rows)
    origin = rng.choice(codes, rows)
    dest = rng.choice(codes, rows)
    same = origin == dest
    dest[same] = np.array(codes)[(np.searchsorted(codes, origin[same]) + 1) % len(codes)]
    distance = rng.integers(300, 2600, rows).astype(float)
    crs_dep_min = rng.integers(5 * 60, 23 * 60, rows)
    block = (distance / 8 + 40).astype(int)

    # Delay risk grows through the day as delays knock on from earlier flights.
    hour = crs_dep_min // 60
    risk = (0.6 + 0.06 * (hour - 5)) \
        * np.vectorize(AIRLINES.get)(airline) \
        * np.vectorize(lambda a: AIRPORTS[a][1])(origin) \
        * SEASON[month] * np.where(dates.dt.dayofweek.isin([4, 6]), 1.15, 1.0)
    base = rng.normal(-4, 6, rows)
    late = rng.random(rows) < np.clip(0.12 * risk, 0, 0.9)
    dep_delay = np.round(base + late * rng.exponential(45, rows))

    cancelled = rng.random(rows) < 0.015 * SEASON[month]
    diverted = (~cancelled) & (rng.random(rows) < 0.002)
    arr_delay = np.round(dep_delay + rng.normal(-3, 7, rows))

    df = pd.DataFrame({
        "Year": year, "Quarter": (month - 1) // 3 + 1, "Month": month, "DayofMonth": day,
        "DayOfWeek": dates.dt.dayofweek + 1, "FlightDate": dates.dt.strftime("%Y-%m-%d"),
        "Reporting_Airline": airline, "Flight_Number_Reporting_Airline": rng.integers(1, 6000, rows),
        "Tail_Number": [f"N{n}{a}" for n, a in zip(rng.integers(100, 999, rows), airline)],
        "Origin": origin, "OriginCityName": [AIRPORTS[o][0] for o in origin],
        "Dest": dest, "DestCityName": [AIRPORTS[d][0] for d in dest],
        "CRSDepTime": hhmm(crs_dep_min), "DepTime": hhmm(crs_dep_min + dep_delay.astype(int)).astype(float),
        "DepDelay": dep_delay, "CRSArrTime": hhmm(crs_dep_min + block),
        "ArrTime": hhmm(crs_dep_min + block + arr_delay.astype(int)).astype(float),
        "ArrDelay": arr_delay, "ArrDel15": (arr_delay >= 15).astype(float),
        "Cancelled": cancelled.astype(float),
        "CancellationCode": np.where(cancelled, rng.choice(list("ABC"), rows, p=[.4, .4, .2]), ""),
        "Diverted": diverted.astype(float), "Distance": distance,
    })
    gone = cancelled | diverted
    df.loc[gone, ["DepTime", "DepDelay", "ArrTime", "ArrDelay", "ArrDel15"]] = np.nan
    df.loc[diverted, ["DepTime", "DepDelay"]] = np.c_[hhmm(crs_dep_min[diverted]), np.zeros(diverted.sum())]

    # Delay causes only exist for flights 15+ minutes late, and add up to the arrival delay.
    is_late = df["ArrDel15"] == 1
    shares = rng.dirichlet([3, 1, 2, 0.05, 3], rows)
    for i, col in enumerate(["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]):
        df[col] = np.where(is_late, np.round(shares[:, i] * df["ArrDelay"].fillna(0)), np.nan)
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("year", type=int)
    p.add_argument("months", type=int, nargs="+")
    p.add_argument("--rows", type=int, default=20000)
    p.add_argument("--out", default="data/sample")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for m in a.months:
        path = out / f"sample_{a.year}_{m:02d}.csv"
        make_month(a.year, m, a.rows).to_csv(path, index=False)
        print(path)


if __name__ == "__main__":
    main()
