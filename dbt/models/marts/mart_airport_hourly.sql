-- How the chance of a late arrival changes through the day at each departure airport.

select
    origin,
    dep_hour,
    count(*)                                        as flights,
    avg(is_late::int) filter (where completed)      as late_rate
from {{ ref('stg_flights') }}
group by 1, 2
