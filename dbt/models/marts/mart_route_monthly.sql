-- Route performance per month, with month-over-month change and a rank.

with monthly as (

    select
        flight_month,
        route,
        origin,
        dest,
        count(*)                                                    as flights,
        count(*) filter (where completed)                           as completed_flights,
        avg(is_late::int) filter (where completed)                  as late_rate,
        avg(cancelled::int)                                         as cancel_rate,
        avg(arr_delay) filter (where completed and is_late)         as avg_delay_when_late
    from {{ ref('stg_flights') }}
    group by 1, 2, 3, 4

)

select
    *,
    late_rate - lag(late_rate) over (partition by route order by flight_month)
                                                                    as late_rate_change,
    rank() over (partition by flight_month order by late_rate desc) as late_rank_in_month
from monthly
-- Routes with very few flights produce noisy percentages.
where flights >= {{ var('min_route_flights', 30) }}
