"""Features for predicting whether a flight will arrive 15+ minutes late.

The most important rule is NO LEAKAGE: a feature may only use information
that exists when the prediction is made. Departure delay, arrival time and
delay causes are all only known after the flight, so they are forbidden.
A model that uses them looks brilliant offline and is useless in practice.

Two feature sets, for two real use cases:
  * schedule   - known days ahead (airline, route, time, date). For travellers booking.
  * day_of     - schedule + how late the aircraft's previous leg arrived.
                 Known a few hours before departure. For airline operations.
"""
from __future__ import annotations

import pandas as pd

TARGET = "is_late"

# Columns that are only known after the flight happened. Never features.
LEAKY_COLUMNS = {
    "is_late", "status", "dep_delay", "arr_delay", "cancelled", "cancellation_code",
    "cancellation_reason", "diverted", "completed", "carrier_delay", "weather_delay",
    "nas_delay", "security_delay", "late_aircraft_delay",
}

CATEGORICAL = ["airline", "origin", "dest"]
SCHEDULE_FEATURES = CATEGORICAL + [
    "dep_hour", "day_of_week", "month", "is_weekend", "distance", "legs_before_today",
    "route_late_rate", "origin_hour_late_rate",   # historical rates, from training data only
]
DAY_OF_FEATURES = SCHEDULE_FEATURES + ["prev_leg_arr_delay"]

FEATURE_SETS = {"schedule": SCHEDULE_FEATURES, "day_of": DAY_OF_FEATURES}

QUERY = """
    select flight_id, flight_date, flight_month, airline, origin, dest, route,
           dep_hour, day_of_week, month, is_weekend, distance,
           legs_before_today, prev_leg_arr_delay, is_late
    from marts.fct_flights
    where completed            -- cancelled/diverted flights have no arrival to predict
"""


def load_flights(conn) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(QUERY)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def time_split(df: pd.DataFrame, test_months: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on earlier months, test on the most recent ones.

    A random split would let the model "see the future" (e.g. a storm week
    appears in both train and test) and overstate accuracy. In production we
    always predict months we haven't seen, so we test the same way.
    """
    months = sorted(df["flight_month"].unique())
    if len(months) <= test_months:
        raise ValueError(f"need more than {test_months} month(s) of data, have {len(months)}")
    cutoff = months[-test_months]
    return df[df["flight_month"] < cutoff].copy(), df[df["flight_month"] >= cutoff].copy()


def rate_tables(train: pd.DataFrame, min_flights: int = 30) -> dict:
    """Historical late rate per route and per (airport, hour), learned from TRAIN only.

    Computing these on all the data would leak test labels into features.
    Rare groups are shrunk toward the overall rate so 3 flights don't claim 100%.
    The tables are saved with the model so the dashboard can use the same numbers.
    """
    overall = float(train[TARGET].mean())

    def smoothed_rate(keys: list[str]) -> pd.Series:
        g = train.groupby(keys)[TARGET].agg(["sum", "count"])
        return ((g["sum"] + min_flights * overall) / (g["count"] + min_flights)).rename("rate")

    return {"overall": overall,
            "route": smoothed_rate(["route"]),
            "origin_hour": smoothed_rate(["origin", "dep_hour"])}


def apply_rates(frame: pd.DataFrame, tables: dict) -> pd.DataFrame:
    f = frame.copy()
    f["route_late_rate"] = f.join(tables["route"], on="route")["rate"].fillna(tables["overall"])
    f["origin_hour_late_rate"] = (
        f.join(tables["origin_hour"], on=["origin", "dep_hour"])["rate"].fillna(tables["overall"])
    )
    return f


def add_history_rates(train: pd.DataFrame, other: pd.DataFrame, min_flights: int = 30,
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = rate_tables(train, min_flights)
    return apply_rates(train, tables), apply_rates(other, tables)


def to_matrix(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    cols = FEATURE_SETS[feature_set]
    leaked = LEAKY_COLUMNS & set(cols)
    if leaked:
        raise ValueError(f"leaky features: {sorted(leaked)}")
    X = df[cols].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    X["is_weekend"] = X["is_weekend"].astype(int)
    for c in X.columns.difference(CATEGORICAL):
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X
