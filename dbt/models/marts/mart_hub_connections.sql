-- How often connections are missed, by hub, airline and scheduled layover.
-- This is the table that answers "how short is too short?".

select
    hub,
    airline,
    case
        when layover_minutes < 45  then '30-44'
        when layover_minutes < 60  then '45-59'
        when layover_minutes < 90  then '60-89'
        when layover_minutes < 120 then '90-119'
        else '120-150'
    end                                                     as layover_band,
    min(layover_minutes)                                    as band_start,
    count(*)                                                as connections,
    count(*) filter (where both_operated)                   as operated,
    avg(is_missed::int) filter (where both_operated)        as miss_rate,
    avg(inbound_disrupted::int)                             as inbound_cancel_rate,
    percentile_cont(0.5) within group (order by actual_transfer_minutes)
        filter (where both_operated)                        as median_transfer_minutes
from {{ ref('fct_connections') }}
group by 1, 2, 3
