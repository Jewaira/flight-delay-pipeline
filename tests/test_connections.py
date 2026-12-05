from datetime import date

import numpy as np
import pandas as pd
import pytest

from ml.connections import (BOOKING, FEATURE_SETS, INFLIGHT, LEAKY, Connection, predict_risk,
                            recall_at, recommend_layover, to_matrix, train_and_evaluate)

HUBS = ["ATL", "DFW", "ORD", "DEN"]
HUB_RISK = {"ATL": 0.8, "DFW": 1.6, "ORD": 1.4, "DEN": 1.0}


def connections(n=6000, months=(1, 2, 3, 4), seed=0) -> pd.DataFrame:
    """Synthetic connections where risk falls with layover, rises in the evening and at DFW."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in months:
        layover = rng.integers(30, 151, n)
        hub = rng.choice(HUBS, n)
        hour = rng.integers(6, 23, n)
        dep_delay = np.round(rng.exponential(12, n) - 4)
        risk = (0.25 * np.exp(-(layover - 30) / 35) * np.vectorize(HUB_RISK.get)(hub)
                * (1 + 0.04 * (hour - 6)))
        risk = np.clip(risk + 0.5 * (dep_delay > layover - 15), 0, 0.95)
        rows.append(pd.DataFrame({
            "connection_id": [f"{m}-{i}" for i in range(n)],
            "flight_month": pd.Timestamp(2024, m, 1), "flight_date": date(2024, m, 10),
            "hub": hub, "airline": rng.choice(["AA", "DL"], n),
            "from_airport": rng.choice(["BOS", "MIA", "SEA"], n),
            "to_airport": rng.choice(["LAX", "PHX", "LAS"], n),
            "layover_minutes": layover, "hub_arr_hour": hour,
            "day_of_week": rng.integers(1, 8, n), "month": m,
            "is_weekend": rng.random(n) < 0.3, "inbound_distance": rng.integers(300, 2500, n),
            "inbound_dep_delay": dep_delay, "inbound_prev_leg_delay": np.nan,
            "is_missed": rng.random(n) < risk,
        }))
    df = pd.concat(rows, ignore_index=True)
    df["inbound_route"] = df["from_airport"] + "-" + df["hub"]
    return df


@pytest.fixture(scope="module")
def trained():
    return train_and_evaluate(connections())


def test_no_outcome_column_is_a_feature():
    assert not LEAKY & set(BOOKING) and not LEAKY & set(INFLIGHT)
    assert "inbound_dep_delay" not in BOOKING          # not known at booking time


def test_leaky_feature_is_refused(monkeypatch):
    import ml.connections as c
    monkeypatch.setitem(c.FEATURE_SETS, "bad", BOOKING + ["outbound_dep_delay"])
    df = connections(n=50, months=(1,))
    df["outbound_dep_delay"] = 0
    df["inbound_route_late_rate"] = df["hub_hour_miss_rate"] = 0.1
    with pytest.raises(ValueError, match="outbound_dep_delay"):
        to_matrix(df, "bad")


def test_models_beat_constant_and_inflight_beats_booking(trained):
    results, _ = trained
    m = results["models"]
    assert m["lightgbm_booking"]["roc_auc"] > m["baseline_constant"]["roc_auc"]
    assert m["lightgbm_inflight"]["roc_auc"] > m["lightgbm_booking"]["roc_auc"]


def _example(**kw):
    base = dict(flight_date=date(2024, 4, 12), hub="DFW", airline="AA", from_airport="BOS",
                to_airport="LAX", hub_arr_hour=19, layover_minutes=45, inbound_distance=1500)
    return Connection(**{**base, **kw})


def test_longer_layover_is_never_riskier(trained):
    _, models = trained
    risks = predict_risk([_example(layover_minutes=m) for m in range(30, 151, 10)],
                         models["booking"], models["tables"])
    assert all(a >= b for a, b in zip(risks, risks[1:]))      # monotone constraint holds


def test_later_inbound_departure_is_never_safer(trained):
    _, models = trained
    risks = predict_risk([_example(inbound_dep_delay=d, inbound_prev_leg_delay=0) for d in (0, 15, 30, 60)],
                         models["inflight"], models["tables"], "inflight")
    assert all(a <= b for a, b in zip(risks, risks[1:]))


def test_recommend_layover_meets_target(trained):
    _, models = trained
    rec = recommend_layover(_example(), models["booking"], models["tables"], target_risk=0.10)
    assert rec["recommended_minutes"] is not None
    risk_at_rec = dict(rec["curve"])[rec["recommended_minutes"]]
    assert risk_at_rec <= 0.10
    assert all(r > 0.10 for m, r in rec["curve"] if m < rec["recommended_minutes"])


def test_risky_hub_needs_longer_layover(trained):
    _, models = trained
    dfw = recommend_layover(_example(hub="DFW"), models["booking"], models["tables"], 0.08)
    atl = recommend_layover(_example(hub="ATL"), models["booking"], models["tables"], 0.08)
    assert (dfw["recommended_minutes"] or 999) >= (atl["recommended_minutes"] or 999)


def test_recall_at():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert recall_at(y, np.linspace(1, 0, 10), 0.2) == 1.0
    assert recall_at(y, np.linspace(0, 1, 10), 0.2) == 0.0


def test_feature_sets_known():
    assert set(FEATURE_SETS) == {"booking", "inflight"}
