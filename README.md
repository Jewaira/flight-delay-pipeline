# Flight Delay Pipeline

**An end-to-end data and ML pipeline for US flight delays: Airflow loads monthly government data into PostgreSQL, dbt turns it into tested analytics tables, LightGBM predicts which flights will be late, and a Streamlit dashboard puts it in front of users.**

[![CI](https://github.com/Jewaira/flight-delay-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Jewaira/flight-delay-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Airflow](https://img.shields.io/badge/Airflow-3.4-017CEE)
![dbt](https://img.shields.io/badge/dbt-1.12-FF694B)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)

![Dashboard overview](docs/screenshots/overview.png)

## Architecture

```mermaid
flowchart LR
    BTS[(BTS on-time data<br/>~500k flights/month)] -->|download.py| A
    subgraph Airflow["Airflow DAG (monthly, retries)"]
        A[fetch] --> B[load<br/>COPY, idempotent] --> C[dbt build<br/>models + 16 tests] --> D[summarize]
    end
    B --> RAW[(raw.flights)]
    C --> STG[staging.stg_flights<br/>business rules]
    STG --> MARTS[(marts<br/>fct_flights, routes,<br/>airlines, airports)]
    MARTS --> ML[LightGBM<br/>delay model]
    MARTS --> DASH[Streamlit dashboard]
    ML --> DASH
```

| Layer | Tool | What it does |
|---|---|---|
| Ingestion | Python, psycopg `COPY` | Downloads a month of [BTS on-time data](https://www.transtats.bts.gov/) and loads it into `raw.flights`. Re-running a month replaces it, never duplicates it. |
| Transformation | dbt | `stg_flights` defines "late" and every other business rule once. Marts pre-compute route, airline and airport-hour tables. 16 data tests stop bad data before it reaches anything downstream. |
| Orchestration | Airflow 3 | Monthly schedule with a 2-month publishing lag, exponential-backoff retries, and parameterised backfills. |
| Model | LightGBM | Predicts a 15+ minute late arrival from information known before departure, evaluated on a time-based split against two baselines. |
| Serving | Streamlit | Route rankings, airline scorecard, delay causes, airport heatmap, and a "check my flight" predictor. |

## Results

Trained on January–March 2024, tested on April 2024. The test month is never seen during training, just like in production.

| Model | ROC AUC | PR AUC | Precision in riskiest 10% | Lift |
|---|---|---|---|---|
| Same probability for every flight | 0.500 | 0.097 | 9.8% | 1.0× |
| Route's historical late rate | 0.530 | 0.106 | 11.3% | 1.16× |
| **LightGBM, schedule features** | **0.587** | **0.128** | **14.9%** | **1.53×** |
| LightGBM, + previous leg's delay | 0.584 | 0.127 | 14.3% | 1.47× |

> **Note:** these numbers and the screenshots come from the synthetic sample data that CI uses (`scripts/make_sample_data.py`), so they show the pipeline working, not real-world accuracy. Run on real BTS data with `python -m ml.train` to get the real results table in `models/RESULTS.md`.

Two models for two real users:

- **schedule**: only uses what's known at booking time (airline, route, date, hour). Useful for a traveller choosing a flight.
- **day_of**: also uses how late the same aircraft's previous flight arrived, which is known a few hours before departure. Useful for airline operations.

## Quick start

```bash
git clone https://github.com/Jewaira/flight-delay-pipeline && cd flight-delay-pipeline
cp .env.sample .env
docker compose up -d --build          # Postgres, Airflow (localhost:8080), dashboard (localhost:8501)
```

Then trigger the `flights_monthly` DAG in Airflow, or run each step yourself:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

python -m pipeline.download 2024 1                    # real data (~30 MB per month)
python -m pipeline.load data/On_Time_*_2024_1.zip
#   offline: python scripts/make_sample_data.py 2024 1 2 3 4 && python -m pipeline.load data/sample/*.csv

(cd dbt && dbt build --profiles-dir .)                # models + data tests
python -m ml.train                                    # writes models/ and models/RESULTS.md
streamlit run dashboard/app.py
```

Airflow backfill for one month: trigger `flights_monthly` with `{"year": 2024, "month": 1}`. Use `FLIGHTS_SOURCE=sample` to run offline.

## SQL highlights

[`sql/analysis/`](sql/analysis) has queries written against the marts:

| Query | Question | Techniques |
|---|---|---|
| [01_worst_routes](sql/analysis/01_worst_routes.sql) | Which routes are late most often, and are they getting worse? | CTEs, `FILTER`, `HAVING`, `LAG`, `RANK`, named `WINDOW` |
| [02_delay_snowball](sql/analysis/02_delay_snowball.sql) | If the aircraft's previous leg was late, how likely is this flight to be late? | `LAG` over aircraft and day (built in `fct_flights`) |
| [03_rolling_7day](sql/analysis/03_rolling_7day.sql) | Daily late rate, smoothed | window frame `ROWS BETWEEN 6 PRECEDING` |
| [04_hub_peak_hours](sql/analysis/04_hub_peak_hours.sql) | Each airport's worst vs best departure hour | `ROW_NUMBER`, `FIRST_VALUE`, top-1 per group |
| [05_airline_blame](sql/analysis/05_airline_blame.sql) | Whose fault are the delays, and how does each airline compare with the industry? | window aggregates without collapsing rows |

## Design decisions

The reasoning behind each choice is in [docs/DESIGN.md](docs/DESIGN.md). In short:

- **Idempotent loads**: delete-and-`COPY` per month in one transaction, so Airflow retries can never duplicate data.
- **Immutable raw layer**: business rules live in dbt, so any rule change is a rebuild, never a data repair.
- **Data tests as a gate**: a failing dbt test fails the DAG and nothing downstream is built on bad data.
- **No leakage**: features are limited to what's known before departure, and the code refuses to train on a forbidden column. Historical rates come from training months only, smoothed for small routes.
- **Time-based evaluation**: test on an unseen later month, and report lift and PR AUC because only about 1 in 5 flights is late.
- **One prediction module**: the dashboard uses the same feature code as training, so there's no training/serving skew.

## Dashboard

`streamlit run dashboard/app.py` opens five tabs:
- **Overview**: daily late rate with a 7-day average
- **Routes**: most often late and most reliable
- **Airlines**: scorecard, plus a chart of delay minutes by cause
- **Airports by hour**: heatmap
- **Check my flight**: the model's late-arrival chance for a planned flight, at every departure hour

## Project structure

```
pipeline/        download, clean, load (stage: ingestion)
sql/             raw schema + showcase analysis queries
dbt/             staging + marts models, generic and singular data tests
dags/            Airflow DAG
ml/              features (leakage guard), training, prediction
dashboard/       Streamlit app
scripts/         synthetic BTS-format data for tests and offline runs
tests/           28 Python tests: unit, Postgres integration, DAG, ML, dashboard (+16 dbt data tests)
```

## Tests and CI

GitHub Actions runs everything against a real PostgreSQL 16 on every push:

1. unit and database tests
2. load 4 months of sample data
3. `dbt build`
4. every SQL query
5. model training (the results table appears in the run summary)
6. a headless dashboard run
7. Airflow DAG tests in their own job

## Data

US Department of Transportation, Bureau of Transportation Statistics, *Reporting Carrier On-Time Performance (1987–present)*. Public domain.
