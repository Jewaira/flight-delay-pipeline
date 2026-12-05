-- Q3. Daily late rate with a 7-day rolling average (smooths out single bad days).
-- Skills: window frame ROWS BETWEEN, date grouping.

with daily as (
    select
        flight_date,
        count(*) filter (where completed)                as flights,
        avg(is_late::int) filter (where completed)       as late_rate
    from staging.stg_flights
    group by flight_date
)

select
    flight_date,
    flights,
    round(100 * late_rate, 1)                                               as pct_late,
    round(100 * avg(late_rate) over (
        order by flight_date rows between 6 preceding and current row), 1) as pct_late_7day_avg
from daily
order by flight_date;
