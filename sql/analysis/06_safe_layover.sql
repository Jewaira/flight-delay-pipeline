-- Q6. How short is too short? For each hub, the shortest layover band where
-- fewer than 5% of connections are missed, next to the miss rate of the shortest band.
-- Skills: aggregation of a pre-built mart, FILTER, MIN with a condition, window FIRST_VALUE.

with by_hub as (
    select
        hub,
        layover_band,
        min(band_start)                                             as band_start,
        sum(operated)                                               as operated,
        sum(miss_rate * operated) / nullif(sum(operated), 0)        as miss_rate
    from marts.mart_hub_connections
    group by hub, layover_band
    having sum(operated) >= 100
),

ranked as (
    select
        *,
        first_value(miss_rate) over (partition by hub order by band_start) as shortest_band_miss_rate
    from by_hub
)

select
    hub,
    round((100 * max(shortest_band_miss_rate))::numeric, 1)                   as pct_missed_30_44_min,
    min(band_start) filter (where miss_rate < 0.05)                             as safe_layover_from_min,
    sum(operated)                                                               as connections
from ranked
group by hub
order by pct_missed_30_44_min desc;
