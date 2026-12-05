"""Monthly flight-delay pipeline.

    pick_month -> fetch -> load -> dbt_build -> summarize

BTS publishes each month's data roughly two months later, so the run on
20 May loads March. Every step is safe to retry: download skips files it
already has, load replaces the month instead of appending, and dbt
rebuilds the tables from scratch. That is why `retries` can be switched
on without fear of duplicates.

Manual backfill of a specific month: trigger the DAG with params
{"year": 2024, "month": 1}.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import Param, dag, get_current_context, task

PROJECT_DIR = Path(os.environ.get("FLIGHTS_PROJECT_DIR", Path(__file__).resolve().parent.parent))
DBT_BIN = os.environ.get("DBT_BIN", "dbt")
# "bts" downloads real data; "sample" generates synthetic data (offline demos and CI).
SOURCE = os.environ.get("FLIGHTS_SOURCE", "bts")
PUBLISH_LAG_MONTHS = 2

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def month_to_load(run_date: datetime, lag: int = PUBLISH_LAG_MONTHS) -> tuple[int, int]:
    """The run on any day of May loads March (lag 2)."""
    index = run_date.year * 12 + (run_date.month - 1) - lag
    return index // 12, index % 12 + 1


@dag(
    dag_id="flights_monthly",
    description="Download BTS on-time data, load to Postgres, rebuild dbt models",
    schedule="0 6 20 * *",                 # 06:00 UTC on the 20th of every month
    start_date=datetime(2024, 3, 1),
    catchup=False,                         # don't auto-run every missed month on first deploy
    max_active_runs=1,                     # two runs writing the same tables would clash
    default_args={
        "retries": 3,
        "retry_delay": timedelta(minutes=10),
        "retry_exponential_backoff": True,  # 10, 20, 40 min: give a flaky website time to recover
    },
    params={
        "year": Param(None, type=["null", "integer"], description="Override: year to load"),
        "month": Param(None, type=["null", "integer"], minimum=1, maximum=12,
                       description="Override: month to load"),
    },
    tags=["flights", "elt"],
    doc_md=__doc__,
)
def flights_monthly():

    @task
    def pick_month() -> dict:
        ctx = get_current_context()
        params = ctx["params"]
        if params.get("year") and params.get("month"):
            return {"year": int(params["year"]), "month": int(params["month"])}
        # Manually triggered runs may have no logical date in Airflow 3: fall back to now.
        run_date = ctx.get("logical_date") or ctx.get("data_interval_end") or datetime.now()
        year, month = month_to_load(run_date)
        return {"year": year, "month": month}

    @task
    def fetch(m: dict) -> str:
        data_dir = PROJECT_DIR / "data"
        if SOURCE == "sample":
            from scripts.make_sample_data import make_month
            path = data_dir / "sample" / f"sample_{m['year']}_{m['month']:02d}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            make_month(m["year"], m["month"], rows=20000).to_csv(path, index=False)
            return str(path)
        from pipeline.download import download_month
        return str(download_month(m["year"], m["month"], data_dir))

    @task
    def load(path: str) -> dict:
        from pipeline.load import load_file
        result = load_file(path)
        if result["inserted"] == 0:
            raise ValueError(f"{path} contained no usable rows")   # fail loudly, don't build on nothing
        result["months"] = [list(m) for m in result["months"]]      # tuples -> JSON-friendly
        return result

    dbt_build = BashOperator(
        task_id="dbt_build",
        # build = run models + run tests; a failing data test fails this task
        bash_command=f"cd {PROJECT_DIR / 'dbt'} && {DBT_BIN} build --profiles-dir .",
        retries=1,                          # a test failure won't fix itself by retrying
    )

    @task
    def summarize(m: dict) -> dict:
        import psycopg
        from pipeline.load import database_url
        with psycopg.connect(database_url()) as conn:
            flights, pct_late = conn.execute(
                """select count(*), round(100 * avg(is_late::int) filter (where completed), 1)
                   from staging.stg_flights where year = %s and month = %s""",
                (m["year"], m["month"]),
            ).fetchone()
        summary = {**m, "flights": flights, "pct_late": float(pct_late or 0)}
        print(f"Loaded {m['year']}-{m['month']:02d}: {flights:,} flights, {summary['pct_late']}% late")
        return summary

    month = pick_month()
    loaded = load(fetch(month))
    loaded >> dbt_build >> summarize(month)


flights_monthly()
