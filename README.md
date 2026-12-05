# Missed-Connection Risk at US Airline Hubs

**How short is too short for a layover, and which passengers are about to miss their connection?** An end-to-end data and ML system built on US Department of Transportation flight data. Airflow loads every flight into PostgreSQL each month, dbt builds tested models of millions of hub connections, LightGBM predicts which connections will be missed, and a Streamlit dashboard turns the predictions into layover recommendations and early rebooking alerts.

[![CI](https://github.com/Jewaira/flight-delay-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Jewaira/flight-delay-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Airflow](https://img.shields.io/badge/Airflow-3.4-017CEE)
![dbt](https://img.shields.io/badge/dbt-1.12-FF694B)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)

## The problem

Airlines sell connections as short as 30 minutes. When the first flight runs late, the passenger misses the second one. The airline then pays to rebook them (often with a hotel night and meal vouchers), the seat on the second flight leaves empty, and the customer is unhappy. Most of this is decided long before the day of travel, when the schedule sets how much time passengers get at the hub.

Real data from January 2024 (547,271 US flights, about 6.2 million possible same-airline connections):

| Scheduled layover | Connections missed |
|---|---|
| 30–44 min | **13.1%** |
| 45–59 min | 8.8% |
| 60–89 min | 6.1% |
| 90–119 min | 3.7% |
| 120–150 min | 2.6% |

- **The hub matters as much as the layover.** For connections under 60 minutes, 14.9% were missed at Dallas–Fort Worth, 14.1% at Chicago O'Hare and 13.0% at Charlotte, against 5.8% at Nashville and 6.1% at Chicago Midway.
- **The time of day matters.** Connections landing at 9–10 pm were missed about 2× as often as morning ones (10–11% vs 4–5%), because delays build up through the day.
- **A simple rule gets it wrong.** In 30.6% of connections where the inbound delay alone should have broken the connection, the passenger still made it, because the outbound flight also left late. Delays at a hub are correlated, so "inbound delay > layover − 15 minutes" is a poor predictor. That's why this needs a model.

*Calculated from the BTS January 2024 file using the connection rules in [`fct_connections`](dbt/models/marts/fct_connections.sql), on a deterministic 10% sample of inbound flights.*

## The solution: two decisions the model supports

| When | Question | Model | Output |
|---|---|---|---|
| **Scheduling and booking** | "Is a 45-minute layover safe for AA at DFW at 7 pm?" | `booking`: hub, airline, airports, layover, hour, date, historical rates | Miss risk, plus the **shortest layover that keeps the risk under a target** (for example 5%) |
| **In flight** | "The inbound left 30 minutes late. Who will miss their onward flight?" | `inflight`: booking features + the inbound's departure delay + its aircraft's previous-leg delay | A risk for every onward connection, so agents can **rebook passengers before they land** instead of at the gate |

Design choices that make the predictions trustworthy:
- **No leakage:** nothing that's only known after the connection (arrival delay, outbound delay, transfer time, cancellations) can be used as a feature. The code refuses to train if one is included.
- **Domain rules built into the model:** LightGBM monotone constraints guarantee that a longer layover is never predicted as riskier, and a later inbound departure never as safer.
- **Tested like production:** trained on earlier months and evaluated on a later unseen month, against two baselines: a constant guess, and the layover-only rule of thumb.
- **An operations metric:** **% of missed connections caught by reviewing the riskiest 10%**, the number an operations team cares about.

## Architecture

```mermaid
flowchart LR
    BTS[(BTS on-time data<br/>~550k flights/month)] -->|download.py| A
    subgraph Airflow["Airflow DAG (monthly, retries)"]
        A[fetch] --> B[load<br/>COPY, idempotent] --> C[dbt build<br/>models + 22 tests] --> D[summarize]
    end
    B --> RAW[(raw.flights)]
    C --> STG[stg_flights<br/>business rules]
    STG --> FCT[(fct_flights<br/>+ aircraft history)]
    FCT --> CX[(fct_connections<br/>inbound → outbound pairs)]
    CX --> HUB[(mart_hub_connections)]
    CX --> ML[LightGBM<br/>booking + in-flight risk]
    FCT --> DELAY[LightGBM<br/>flight delay model]
    HUB --> DASH[Streamlit dashboard]
    ML --> DASH
    DELAY --> DASH
```

| Layer | Tool | What it does |
|---|---|---|
| Ingestion | Python, psycopg `COPY` | Downloads a month of [BTS on-time data](https://www.transtats.bts.gov/) and loads it into `raw.flights`. Re-running a month replaces it, never duplicates it. |
| Transformation | dbt | `stg_flights` defines "late" once. `fct_connections` pairs every inbound flight with each same-airline departure 30–150 minutes later at the same hub, and labels the outcome: made, missed, or cancelled. 22 data tests gate every build. |
| Orchestration | Airflow 3 | Monthly schedule with a 2-month publishing lag, exponential-backoff retries, and parameterised backfills. |
| Models | LightGBM | Connection risk (booking and in-flight) with monotone constraints, plus a flight-level delay model. |
| Serving | Streamlit | Connection-risk planner with a safe-layover recommendation and in-flight alerts; delay dashboards by route, airline and airport. |

**What counts as missed:** both flights operated, but the passenger had under 15 minutes between landing and the outbound departure (gate doors close about 10–15 minutes before pushback). Cancellations are tracked separately, because no layover length fixes them.

## Quick start

```bash
git clone https://github.com/Jewaira/flight-delay-pipeline && cd flight-delay-pipeline
cp .env.sample .env
docker compose up -d --build          # Postgres, Airflow (localhost:8080), dashboard (localhost:8501)
```

Or step by step:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

python -m pipeline.download 2024 1                    # real data (~28 MB per month); repeat for more months
python -m pipeline.load data/On_Time_*_2024_1.zip
#   offline: python scripts/make_sample_data.py 2024 1 2 3 4 && python -m pipeline.load data/sample/*.csv

(cd dbt && dbt build --profiles-dir .)                # models + data tests
python -m ml.connections                              # connection-risk models -> models/CONNECTIONS.md
python -m ml.train                                    # flight delay model -> models/RESULTS.md
streamlit run dashboard/app.py
```

`fct_connections` uses a deterministic 10% sample of inbound flights by default, because one real month produces about 6 million connections. Change it with `dbt build --vars '{connection_sample_pct: 25}'`.

**Model scores:** train on at least 6 real months (12 is better, to cover every season). The results table is written to `models/CONNECTIONS.md`. CI runs the same steps on synthetic data in the BTS format, and posts its table in the run summary to prove the pipeline works end to end. Those synthetic scores are not real-world accuracy.

## SQL highlights

| Query | Question | Techniques |
|---|---|---|
| [06_safe_layover](sql/analysis/06_safe_layover.sql) | For each hub, how often do 30–44 min connections fail, and what layover is safe? | aggregate over a mart, `FILTER`, `FIRST_VALUE` |
| [fct_connections](dbt/models/marts/fct_connections.sql) | Build every bookable connection and its outcome | self-join with a time window, interval arithmetic, overnight handling, Jinja variables |
| [01_worst_routes](sql/analysis/01_worst_routes.sql) | Which routes are late most often, and are they getting worse? | CTEs, `HAVING`, `LAG`, `RANK`, named `WINDOW` |
| [02_delay_snowball](sql/analysis/02_delay_snowball.sql) | If the aircraft's previous leg was late, how likely is this flight to be late? | `LAG` over aircraft and day |
| [03_rolling_7day](sql/analysis/03_rolling_7day.sql) | Daily late rate, smoothed | `ROWS BETWEEN 6 PRECEDING` |
| [04_hub_peak_hours](sql/analysis/04_hub_peak_hours.sql) | Each airport's worst vs best departure hour | `ROW_NUMBER`, `FIRST_VALUE` |
| [05_airline_blame](sql/analysis/05_airline_blame.sql) | Whose fault are the delays? | window aggregates without collapsing rows |

## Design decisions

Full reasoning is in [docs/DESIGN.md](docs/DESIGN.md). In short:

- **Idempotent loads:** delete-and-`COPY` per month in one transaction, so Airflow retries can never duplicate data.
- **An immutable raw layer:** business rules live in dbt, so a rule change means a rebuild, never a data repair.
- **Data tests as a gate:** a failing dbt test fails the DAG, and nothing downstream is built on bad data.
- **Connections built from flights:** BTS has no passenger itineraries, so the model learns from every connection an airline could sell. It's an honest stand-in for real bookings, and the [assumptions](docs/DESIGN.md#connections) are written down.
- **No leakage and time-based evaluation** for both models, plus monotone constraints so the risk curves always make sense.
- **One prediction module** shared by training and the dashboard, so there's no training/serving skew.

## Project structure

```
pipeline/        download, clean, load
sql/             raw schema + analysis queries
dbt/             staging, flights, connections and hub marts; 22 data tests
dags/            Airflow DAG
ml/              connections.py (connection risk), features/train/predict (flight delay)
dashboard/       Streamlit app: connection-risk planner + delay dashboards
scripts/         synthetic BTS-format data for tests and offline runs
tests/           37 Python tests: unit, Postgres integration, DAG, ML, dashboard
```

## Tests and CI

GitHub Actions runs on every push, against a real PostgreSQL 16:
1. unit and database tests
2. load 4 months of synthetic data
3. `dbt build`
4. every SQL query
5. both models trained (the results tables appear in the run summary)
6. a headless dashboard run
7. Airflow DAG tests, in their own job

## Data

US Department of Transportation, Bureau of Transportation Statistics, *Reporting Carrier On-Time Performance (1987–present)*. Public domain.
