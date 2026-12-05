"""DAG checks. Skipped when Airflow isn't installed (it lives in its own environment)."""
from datetime import datetime

import pytest

pytest.importorskip("airflow")

from airflow.dag_processing.dagbag import DagBag  # noqa: E402

from dags.flights_monthly import month_to_load  # noqa: E402


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder="dags")


def test_dag_imports_without_errors(dagbag):
    assert dagbag.import_errors == {}
    assert "flights_monthly" in dagbag.dags


def test_task_order(dagbag):
    dag = dagbag.dags["flights_monthly"]
    assert {t.task_id for t in dag.tasks} == {"pick_month", "fetch", "load", "dbt_build", "summarize"}
    assert dag.get_task("load").downstream_task_ids == {"dbt_build"}
    assert dag.get_task("dbt_build").downstream_task_ids == {"summarize"}


def test_retries_are_on(dagbag):
    dag = dagbag.dags["flights_monthly"]
    assert dag.get_task("fetch").retries == 3
    assert dag.max_active_runs == 1


@pytest.mark.parametrize("run, expected", [
    (datetime(2024, 5, 20), (2024, 3)),
    (datetime(2024, 2, 20), (2023, 12)),   # crosses the year boundary
    (datetime(2024, 1, 20), (2023, 11)),
])
def test_month_to_load(run, expected):
    assert month_to_load(run) == expected
