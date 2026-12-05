import numpy as np
import pandas as pd
import pytest

from ml.features import (DAY_OF_FEATURES, LEAKY_COLUMNS, SCHEDULE_FEATURES, add_history_rates,
                         time_split, to_matrix)
from ml.train import evaluate, results_table, train_and_evaluate
from pipeline.transform import clean
from scripts.make_sample_data import make_month


def fct_like(months=(1, 2, 3), rows=3000) -> pd.DataFrame:
    """Build the same columns ml.features.QUERY returns, without a database."""
    df = clean(pd.concat([make_month(2024, m, rows) for m in months], ignore_index=True))
    df = df[~df["cancelled"] & ~df["diverted"]].copy()
    df["flight_id"] = np.arange(len(df))
    df["flight_month"] = pd.to_datetime(df["flight_date"]).dt.to_period("M").dt.to_timestamp()
    df["route"] = df["origin"] + "-" + df["dest"]
    df["dep_hour"] = df["crs_dep_time"] // 100
    df["is_weekend"] = df["day_of_week"].isin([6, 7])
    df["legs_before_today"] = 0
    df["prev_leg_arr_delay"] = np.nan
    df["is_late"] = df["arr_del15"].fillna(False).astype(bool)
    return df


def test_no_feature_is_known_only_after_the_flight():
    assert not LEAKY_COLUMNS & set(SCHEDULE_FEATURES)
    assert not LEAKY_COLUMNS & set(DAY_OF_FEATURES)


def test_to_matrix_refuses_leaky_feature(monkeypatch):
    import ml.features as f
    monkeypatch.setitem(f.FEATURE_SETS, "bad", SCHEDULE_FEATURES + ["dep_delay"])
    with pytest.raises(ValueError, match="dep_delay"):
        to_matrix(fct_like(rows=200), "bad")


def test_time_split_tests_on_the_latest_month_only():
    train, test = time_split(fct_like())
    assert train["flight_month"].max() < test["flight_month"].min()
    assert test["flight_month"].nunique() == 1


def test_time_split_needs_history():
    with pytest.raises(ValueError):
        time_split(fct_like(months=(1,), rows=200))


def test_history_rates_ignore_test_labels():
    train, test = time_split(fct_like())
    _, a = add_history_rates(train, test)
    flipped = test.copy()
    flipped["is_late"] = ~flipped["is_late"]
    _, b = add_history_rates(train, flipped)
    pd.testing.assert_series_equal(a["route_late_rate"], b["route_late_rate"])


def test_rare_routes_are_shrunk_toward_overall_rate():
    train, test = time_split(fct_like())
    train = train.copy()
    train.loc[train.index[:3], "route"] = "ZZZ-YYY"
    train.loc[train.index[:3], "is_late"] = True          # 3 of 3 late = 100%...
    tr, _ = add_history_rates(train, test)
    assert tr.loc[train.index[0], "route_late_rate"] < 0.3  # ...but we don't believe it


def test_evaluate_random_vs_perfect():
    y = np.array([0] * 90 + [1] * 10)
    assert evaluate(y, np.full(100, 0.1))["roc_auc"] == 0.5
    perfect = evaluate(y, y.astype(float))
    assert perfect["roc_auc"] == 1.0 and perfect["top10_lift"] == 10.0


def test_end_to_end_beats_constant_baseline():
    results, models = train_and_evaluate(fct_like(rows=4000))
    m = results["models"]
    assert m["lightgbm_schedule"]["roc_auc"] > m["baseline_constant"]["roc_auc"]
    assert set(models) == {"schedule", "day_of", "rate_tables"}
    assert "| lightgbm_schedule |" in results_table(results)
