"""Missed-connection risk: will a passenger make their connection at the hub?

The business problem
--------------------
Airlines sell connections as short as 30-45 minutes. On real January 2024 BTS
data, 13% of 30-44 minute connections were missed, against 2.6% for 2-hour
layovers. Every missed connection means a rebooking, often a hotel night, and
an unhappy customer. Two decisions can be improved with a model:

  1. Booking time  - "Is this layover safe?" For a hub, airline, arrival hour and
     date, recommend the shortest layover that keeps the miss risk under a
     target (default 5%). Used when building schedules or showing itineraries.
  2. In flight     - The inbound flight has just left late. Which onward
     connections are now at risk? Flag them early so agents can rebook
     passengers before they land, instead of at the gate.

Rules for the features (no leakage):
  booking  - only what is in the schedule: hub, airline, airports, layover, hour, date.
  inflight - booking features + how late the inbound flight departed (known the
             moment it pushes back) + how late its aircraft's previous leg arrived.
Never used: inbound arrival delay, outbound departure delay, actual transfer
time or cancellations, which are all only known after the connection happened.

Usage:
    python -m ml.connections          # train, evaluate, write models/ + CONNECTIONS.md
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psycopg

from ml.features import time_split
from ml.train import evaluate
from pipeline.load import database_url

TARGET = "is_missed"
OUT = Path("models")
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

LEAKY = {
    "is_missed", "status", "inbound_arr_delay", "outbound_dep_delay", "actual_transfer_minutes",
    "inbound_disrupted", "outbound_disrupted", "both_operated",
}
CATEGORICAL = ["hub", "airline", "from_airport", "to_airport"]
BOOKING = CATEGORICAL + [
    "layover_minutes", "hub_arr_hour", "day_of_week", "month", "is_weekend", "inbound_distance",
    "inbound_route_late_rate", "hub_hour_miss_rate",
]
INFLIGHT = BOOKING + ["inbound_dep_delay", "inbound_prev_leg_delay"]
FEATURE_SETS = {"booking": BOOKING, "inflight": INFLIGHT}

# Domain knowledge the model must respect: a longer layover can never make a
# connection riskier, and a later inbound departure can never make it safer.
MONOTONE = {"layover_minutes": -1, "inbound_dep_delay": 1}

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
              verbose=-1, random_state=42)

QUERY = """
    select connection_id, flight_month, flight_date, hub, airline, from_airport, to_airport,
           inbound_route, layover_minutes, hub_arr_hour, day_of_week, month, is_weekend,
           inbound_distance, inbound_dep_delay, inbound_prev_leg_delay, is_missed
    from marts.fct_connections
    where both_operated          -- cancellations are a different problem from tight layovers
"""


def load_connections(conn) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(QUERY)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def _smoothed(train: pd.DataFrame, keys: list[str], target: str, k: int = 50) -> pd.Series:
    overall = train[target].mean()
    g = train.groupby(keys)[target].agg(["sum", "count"])
    return ((g["sum"] + k * overall) / (g["count"] + k)).rename("rate")


def rate_tables(train: pd.DataFrame, flights_late: pd.DataFrame | None = None) -> dict:
    """Historical rates from TRAINING months only (see ml/features.py for why)."""
    tables = {"overall_miss": float(train[TARGET].mean()),
              "hub_hour": _smoothed(train, ["hub", "hub_arr_hour"], TARGET)}
    if flights_late is not None and len(flights_late):
        tables["route"] = _smoothed(flights_late, ["route"], "is_late")
        tables["overall_late"] = float(flights_late["is_late"].mean())
    else:  # fall back to the connection data itself
        tables["route"] = _smoothed(train.rename(columns={"inbound_route": "route"}), ["route"], TARGET)
        tables["overall_late"] = tables["overall_miss"]
    return tables


def apply_tables(df: pd.DataFrame, t: dict) -> pd.DataFrame:
    f = df.copy()
    f["inbound_route_late_rate"] = f.join(t["route"], on="inbound_route")["rate"].fillna(t["overall_late"])
    f["hub_hour_miss_rate"] = f.join(t["hub_hour"], on=["hub", "hub_arr_hour"])["rate"].fillna(t["overall_miss"])
    return f


def to_matrix(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    cols = FEATURE_SETS[feature_set]
    leaked = LEAKY & set(cols)
    if leaked:
        raise ValueError(f"leaky features: {sorted(leaked)}")
    X = df[cols].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    X["is_weekend"] = X["is_weekend"].astype(int)
    for c in X.columns.difference(CATEGORICAL):
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def _model(feature_set: str) -> lgb.LGBMClassifier:
    cols = FEATURE_SETS[feature_set]
    return lgb.LGBMClassifier(**PARAMS, monotone_constraints=[MONOTONE.get(c, 0) for c in cols])


def recall_at(y: np.ndarray, p: np.ndarray, share: float = 0.10) -> float:
    """Share of all missed connections caught if agents review only the riskiest `share`."""
    k = max(1, int(len(p) * share))
    top = np.argsort(-p)[:k]
    return float(y[top].sum() / max(1, y.sum()))


def train_and_evaluate(df: pd.DataFrame, flights_late: pd.DataFrame | None = None,
                       test_months: int = 1) -> tuple[dict, dict]:
    train, test = time_split(df, test_months)
    tables = rate_tables(train, flights_late)
    train, test = apply_tables(train, tables), apply_tables(test, tables)
    y_tr = train[TARGET].astype(int).to_numpy()
    y_te = test[TARGET].astype(int).to_numpy()

    def score(p: np.ndarray) -> dict:
        m = evaluate(y_te, p)
        m["recall_top10"] = round(recall_at(y_te, p), 4)
        return m

    results = {
        "train_months": sorted(str(m) for m in train["flight_month"].unique()),
        "test_months": sorted(str(m) for m in test["flight_month"].unique()),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_miss_rate": round(float(y_te.mean()), 4),
        "models": {},
    }
    # Baseline 1: every connection gets the same risk.
    results["models"]["baseline_constant"] = score(np.full(len(y_te), y_tr.mean()))
    # Baseline 2: the airline rule of thumb - risk depends only on the layover length.
    by_layover = train.groupby(train["layover_minutes"] // 15)[TARGET].mean()
    results["models"]["baseline_layover_only"] = score(
        (test["layover_minutes"] // 15).map(by_layover).fillna(y_tr.mean()).to_numpy())

    models = {}
    for name in FEATURE_SETS:
        model = _model(name)
        model.fit(to_matrix(train, name), y_tr, categorical_feature=CATEGORICAL)
        results["models"][f"lightgbm_{name}"] = score(model.predict_proba(to_matrix(test, name))[:, 1])
        models[name] = model
    models["tables"] = tables
    return results, models


# ---------------------------------------------------------------- serving

@dataclass
class Connection:
    flight_date: date
    hub: str
    airline: str
    from_airport: str
    to_airport: str
    hub_arr_hour: int
    layover_minutes: int
    inbound_distance: float
    inbound_dep_delay: float | None = None      # in-flight only
    inbound_prev_leg_delay: float | None = None  # in-flight only


def _frame(conns: list[Connection]) -> pd.DataFrame:
    df = pd.DataFrame([c.__dict__ for c in conns])
    d = pd.to_datetime(df["flight_date"])
    df["inbound_route"] = df["from_airport"] + "-" + df["hub"]
    df["month"] = d.dt.month
    df["day_of_week"] = d.dt.dayofweek + 1
    df["is_weekend"] = df["day_of_week"].isin([6, 7])
    return df


def predict_risk(conns: list[Connection], model, tables, feature_set: str = "booking") -> list[float]:
    X = to_matrix(apply_tables(_frame(conns), tables), feature_set)
    return model.predict_proba(X)[:, 1].round(4).tolist()


def recommend_layover(conn: Connection, model, tables, target_risk: float = 0.05,
                      options: range = range(30, 151, 5)) -> dict:
    """Shortest layover whose predicted miss risk is at or below `target_risk`."""
    trials = [Connection(**{**conn.__dict__, "layover_minutes": m}) for m in options]
    risks = predict_risk(trials, model, tables)
    curve = list(zip(options, risks))
    safe = next((m for m, r in curve if r <= target_risk), None)
    return {"recommended_minutes": safe, "target_risk": target_risk, "curve": curve}


def load_artifacts(model_dir: Path = MODEL_DIR, feature_set: str = "booking"):
    return (joblib.load(model_dir / f"connection_model_{feature_set}.joblib"),
            joblib.load(model_dir / "connection_tables.joblib"))


# ---------------------------------------------------------------- report

def results_table(r: dict) -> str:
    rows = ["| Model | ROC AUC | PR AUC | Precision in top 10% | Lift | Misses caught in top 10% |",
            "|---|---|---|---|---|---|"]
    for name, m in r["models"].items():
        rows.append(f"| {name} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | "
                    f"{100 * m['top10_precision']:.1f}% | {m['top10_lift']}x | {100 * m['recall_top10']:.1f}% |")
    head = (f"Trained on {', '.join(r['train_months'])} ({r['train_rows']:,} connections); tested on "
            f"{', '.join(r['test_months'])} ({r['test_rows']:,} connections, "
            f"{100 * r['test_miss_rate']:.1f}% missed).\n\n")
    return head + "\n".join(rows) + "\n"


def main() -> None:
    with psycopg.connect(database_url()) as conn:
        df = load_connections(conn)
        with conn.cursor() as cur:
            cur.execute("select route, flight_month, is_late from marts.fct_flights where completed")
            flights = pd.DataFrame(cur.fetchall(), columns=["route", "flight_month", "is_late"])
    cutoff = sorted(df["flight_month"].unique())[-1]
    results, models = train_and_evaluate(df, flights[flights["flight_month"] < cutoff])
    OUT.mkdir(exist_ok=True)
    joblib.dump(models.pop("tables"), OUT / "connection_tables.joblib")
    for name, model in models.items():
        joblib.dump(model, OUT / f"connection_model_{name}.joblib")
    (OUT / "connection_metrics.json").write_text(json.dumps(results, indent=2))
    table = results_table(results)
    (OUT / "CONNECTIONS.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
