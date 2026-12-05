#!/usr/bin/env bash
# Create Airflow's own metadata database (separate from our flight data) if
# it doesn't exist yet, then start Airflow in all-in-one "standalone" mode.
set -euo pipefail
python - <<'PY'
import psycopg
with psycopg.connect("host=postgres dbname=flights user=flights password=flights", autocommit=True) as c:
    if not c.execute("select 1 from pg_database where datname = 'airflow'").fetchone():
        c.execute("create database airflow")
        print("created database 'airflow'")
PY
exec airflow standalone
