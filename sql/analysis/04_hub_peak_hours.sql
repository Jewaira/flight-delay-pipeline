-- Q4. For each airport, which departure hour is worst, and how much worse than
-- that airport's best hour? Useful advice: "fly from ORD before 9am".
-- Skills: FIRST_VALUE / ROW_NUMBER to pick the top row per group, self-comparison.

with hourly as (
    select origin, dep_hour, flights, late_rate
    from marts.mart_airport_hourly
    where flights >= 100
),

scored as (
    select
        origin,
        dep_hour,
        late_rate,
        row_number()  over (partition by origin order by late_rate desc) as worst_rank,
        min(late_rate) over (partition by origin)                        as best_rate,
        first_value(dep_hour) over (partition by origin order by late_rate) as best_hour
    from hourly
)

select
    origin,
    dep_hour                                as worst_hour,
    round(100 * late_rate, 1)               as pct_late_worst_hour,
    best_hour,
    round(100 * best_rate, 1)               as pct_late_best_hour,
    round(late_rate / nullif(best_rate, 0), 1) as times_worse
from scored
where worst_rank = 1
order by times_worse desc;
