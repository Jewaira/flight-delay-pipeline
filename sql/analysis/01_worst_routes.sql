-- Q1. Which routes are late most often, and are they getting better or worse?
-- Skills: CTE, aggregate FILTER, HAVING, window LAG, RANK.

with route_month as (
    select
        route,
        flight_month,
        count(*)                                    as flights,
        avg(is_late::int) filter (where completed)  as late_rate
    from staging.stg_flights
    group by route, flight_month
    having count(*) >= 50
),

ranked as (
    select
        route,
        flight_month,
        flights,
        round(100 * late_rate, 1)                                           as pct_late,
        round(100 * (late_rate - lag(late_rate) over w), 1)                 as change_vs_prev_month,
        rank() over (partition by flight_month order by late_rate desc)     as rank_in_month
    from route_month
    window w as (partition by route order by flight_month)
)

select *
from ranked
where flight_month = (select max(flight_month) from ranked)
  and rank_in_month <= 10
order by rank_in_month;
