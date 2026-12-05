"""Score a single planned flight with the schedule model.

Shared by the dashboard and (later) the prediction API, so both apply
exactly the same feature logic as training did.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from ml.features import apply_rates, to_matrix

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class PlannedFlight:
    flight_date: date
    airline: str
    origin: str
    dest: str
    dep_hour: int
    distance: float
    legs_before_today: int = 0


def load_artifacts(model_dir: Path = MODEL_DIR, feature_set: str = "schedule"):
    return (joblib.load(model_dir / f"delay_model_{feature_set}.joblib"),
            joblib.load(model_dir / "rate_tables.joblib"))


def to_frame(flights: list[PlannedFlight]) -> pd.DataFrame:
    df = pd.DataFrame([f.__dict__ for f in flights])
    dates = pd.to_datetime(df["flight_date"])
    df["route"] = df["origin"] + "-" + df["dest"]
    df["month"] = dates.dt.month
    df["day_of_week"] = dates.dt.dayofweek + 1          # 1 = Monday, as in BTS
    df["is_weekend"] = df["day_of_week"].isin([6, 7])
    return df


def predict_proba(flights: list[PlannedFlight], model, tables) -> list[float]:
    X = to_matrix(apply_rates(to_frame(flights), tables), "schedule")
    return model.predict_proba(X)[:, 1].round(4).tolist()
