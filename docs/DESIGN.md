# Design decisions

## Ingestion

**Raw data is never edited.** `raw.flights` holds BTS data exactly as published, only renamed to snake_case. All interpretation happens in dbt, so if a rule changes (for example, what counts as "late"), everything downstream is rebuilt from raw. Nothing has to be patched by hand.

**Loads are idempotent.** For each month in a file, `load.py` deletes that month's rows and then `COPY`s the new ones, inside one transaction. Running the same file twice gives the same table. If the load fails halfway, the transaction rolls back and the old data is still there. This is what makes automatic retries in Airflow safe.

**`COPY`, not `INSERT`.** A month is about 500k rows. Streaming them with `COPY` loads 150k rows in about 2.5 seconds; row-by-row inserts are far slower.

**Unknown stays unknown.** BTS leaves "arrived 15+ minutes late" blank for cancelled flights. The cleaner keeps that as `NULL` rather than `false`. Otherwise cancellations would count as on-time flights and flatter every airline's numbers.

**Downloads are atomic.** Files are written to `.part` and renamed only when complete, so an interrupted download can never pass for a finished one.

## Transformation (dbt)

**One definition of every business rule.** `stg_flights` defines late, on-time, cancelled and diverted, the departure period, and a stable `flight_id`. Every mart, the model and the dashboard read from it, so they can't disagree.

**Views for staging, tables for marts.** Staging is a view: no storage, always current. Marts are tables because dashboards and training read them repeatedly.

**Tests are a gate, not a report.** `dbt build` runs tests in dependency order. If the cancelled-flights or delay-causes check fails, the marts that depend on it are skipped, and in Airflow the run fails. Bad data never reaches a dashboard silently. There are three kinds of test:
- built-in: `unique`, `not_null`, `accepted_values`
- a reusable `in_range` test
- one-off rule checks: "cancelled flights have no arrival delay" and "delay causes add up to the arrival delay"

**Aircraft history with a window function.** `fct_flights` uses `LAG(arr_delay) OVER (PARTITION BY tail_number, flight_date ORDER BY crs_dep_time)` to attach how late the same aircraft's previous leg was. Delays travel with the plane, so this is the strongest same-day predictor.

## Orchestration (Airflow)

- **Publishing lag.** BTS releases a month roughly two months later, so the run on the 20th of May loads March.
- **Retries with exponential backoff** (10, 20, then 40 minutes) on download and load, which is safe because of idempotency. `dbt_build` retries only once: a failing data test won't fix itself.
- **`max_active_runs=1`**, because two runs writing the same tables would clash.
- **`catchup=False`**. History is loaded deliberately, with `{"year": ..., "month": ...}` params, not by accident on first deploy.
- **dbt has its own virtual environment in the image**, because Airflow and dbt pin conflicting versions of shared libraries.

## Model

**No leakage by construction.** `LEAKY_COLUMNS` lists everything only known after the flight: departure delay, arrival delay, delay causes, cancellation. `to_matrix` refuses to build features that include any of them, and a test checks this. Departure delay alone would push ROC AUC to about 0.95, and the model would be useless.

**Time-based split.** Train on earlier months, test on the latest one. A random split puts the same storm week in both train and test and overstates accuracy.

**Smoothed target encoding from training data only.** Route and airport-hour late rates are computed on training months and shrunk toward the overall rate. A route with 3 flights, all late, doesn't get 100%. A test checks that flipping every test label leaves the features unchanged.

**Metrics for a rare event.** About 1 in 5 flights is late, so "accuracy" rewards predicting "never late". The results report:
- ROC AUC (ranking)
- PR AUC (compare against the late rate)
- Brier score (probability quality)
- precision and lift in the riskiest 10%: if operations staff check only those flights, how many more late ones do they catch than by picking at random?

**Baselines.** A constant guess, and the rule an analyst would try first (the route's historical late rate). The model is only worth having if it beats both.

## Serving

**Training/serving parity.** `ml/predict.py` builds features with the same functions as training, using the rate tables saved next to the model. Scoring one flight gives the same probability as scoring it inside a batch. That's worth checking, because categorical features are a common source of mismatch.

**The dashboard reads only marts**, with query results cached for 10 minutes (`st.cache_data`) and the model loaded once (`st.cache_resource`).

## Connections

**Why connections.** A flight-level delay model answers "will this flight be late?", which nobody pays for directly. A missed connection has a clear owner and cost: the airline rebooks the passenger, often pays for a hotel, and loses a seat on the onward flight. So the project models the connection.

**How connections are built.** BTS has no passenger itineraries. `fct_connections` therefore pairs every inbound flight with each departure on the **same airline** from the same hub, **30–150 minutes** after the scheduled arrival, excluding flights back to the origin. This is every connection the airline could sell. Both times are in the hub's local time, so no time-zone conversion is needed. An arrival is treated as next-day when the clock "goes back" by more than 4 hours (red-eyes); smaller backward steps are westbound time-zone changes on the same day.

**What counts as missed.** Both flights operated, and the actual transfer time (outbound scheduled departure + departure delay − inbound scheduled arrival − arrival delay) was under **15 minutes**, roughly when gate doors close. Cancellations are labelled separately (`inbound_cancelled`, `outbound_cancelled`) and left out of model training, because no layover length fixes them. A singular dbt test checks that the labels match the times.

**Assumptions, stated openly.**
- These are possible connections, not booked ones, and every one counts equally. Real passenger volumes are concentrated on banks of connections at big hubs.
- Only same-airline connections are included. Regional partners flying for a mainline airline (for example Endeavor for Delta) report under their own code, so some real connections are missing.
- The 15-minute threshold is configurable with `--vars '{min_transfer_minutes: 20}'`.

**Size.** One real month produces about 6.2 million connections, so a deterministic 10% sample of inbound flights is the default (`connection_sample_pct`). The hash-based sample is stable between runs, so rebuilds don't change the data.

**Two models for two moments.**
- `booking` uses only schedule information.
- `inflight` adds the inbound flight's departure delay, which is known the moment it pushes back, and its aircraft's previous-leg delay.

Arrival delay, outbound delay and transfer time are banned as features (`LEAKY`), and `to_matrix` refuses them.

**Monotone constraints.** LightGBM is told that risk can only fall as the layover grows, and only rise as the inbound departure delay grows. Without this, a model trained on noisy data can say a 65-minute layover is riskier than a 60-minute one, and the safe-layover recommendation would jump around. Tests check both rules and that the recommendation meets its target.

**Why a model beats the rule of thumb.** In January 2024, 30.6% of connections whose inbound delay alone should have broken them were still made, because the outbound also left late. Delays at a hub are correlated (weather, congestion, airlines holding flights), so the outcome depends on the hub, the hour and the day, not just the inbound delay.

**Metric.** Besides ROC AUC and PR AUC, the results report the share of missed connections found by reviewing only the riskiest 10%. That's what an operations desk can act on in the hour before a bank of flights lands.
