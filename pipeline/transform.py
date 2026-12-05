"""Turn a BTS on-time CSV into rows that match raw.flights.

Everything here is a pure function (DataFrame in, DataFrame out) with no
database, which makes it easy to unit-test.
"""
from __future__ import annotations

import pandas as pd

# BTS column name -> our column name. Only these columns are kept.
COLUMN_MAP = {
    "FlightDate": "flight_date",
    "Year": "year",
    "Month": "month",
    "DayOfWeek": "day_of_week",
    "Reporting_Airline": "airline",
    "Flight_Number_Reporting_Airline": "flight_number",
    "Tail_Number": "tail_number",
    "Origin": "origin",
    "OriginCityName": "origin_city",
    "Dest": "dest",
    "DestCityName": "dest_city",
    "CRSDepTime": "crs_dep_time",
    "DepTime": "dep_time",
    "DepDelay": "dep_delay",
    "CRSArrTime": "crs_arr_time",
    "ArrTime": "arr_time",
    "ArrDelay": "arr_delay",
    "ArrDel15": "arr_del15",
    "Cancelled": "cancelled",
    "CancellationCode": "cancellation_code",
    "Diverted": "diverted",
    "Distance": "distance",
    "CarrierDelay": "carrier_delay",
    "WeatherDelay": "weather_delay",
    "NASDelay": "nas_delay",
    "SecurityDelay": "security_delay",
    "LateAircraftDelay": "late_aircraft_delay",
}

RAW_COLUMNS = list(COLUMN_MAP.values())

BOOL_COLUMNS = ["arr_del15", "cancelled", "diverted"]
INT_COLUMNS = ["year", "month", "day_of_week", "flight_number",
               "crs_dep_time", "dep_time", "crs_arr_time", "arr_time"]


class SchemaError(ValueError):
    """The file is missing columns we need, so it is probably not a BTS file."""


def clean(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMN_MAP) - set(df.columns)
    if missing:
        raise SchemaError(f"missing BTS columns: {sorted(missing)}")

    out = df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).copy()

    out["flight_date"] = pd.to_datetime(out["flight_date"]).dt.date

    # BTS stores flags as 0.0 / 1.0 and leaves them empty when unknown
    # (e.g. arr_del15 is empty for cancelled flights). Keep "unknown" as NULL.
    for col in BOOL_COLUMNS:
        out[col] = out[col].map({1: True, 0: False, 1.0: True, 0.0: False}).astype("boolean")

    # Times like 2400.0 come in as floats; nullable Int keeps NaN as NULL.
    for col in INT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").round().astype("Int64")

    # BTS uses 2400 for midnight; Postgres-friendly hhmm wants 0.
    for col in ["crs_dep_time", "dep_time", "crs_arr_time", "arr_time"]:
        out.loc[out[col] == 2400, col] = 0

    for col in ["tail_number", "cancellation_code", "origin_city", "dest_city"]:
        out[col] = out[col].where(out[col].notna() & (out[col].astype(str).str.strip() != ""), None)

    # Rows without the essentials can't be used anywhere downstream.
    out = out.dropna(subset=["flight_date", "airline", "flight_number", "origin", "dest"])
    return out.reset_index(drop=True)


def months_in(df: pd.DataFrame) -> list[tuple[int, int]]:
    """Which (year, month) pairs a cleaned file covers. Used to make loads idempotent."""
    pairs = df[["year", "month"]].drop_duplicates().itertuples(index=False)
    return sorted((int(y), int(m)) for y, m in pairs)
