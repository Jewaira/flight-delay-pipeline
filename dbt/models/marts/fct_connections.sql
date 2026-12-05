-- One row per bookable connection: an inbound flight into a hub followed by an
-- outbound flight from that hub on the same airline, 30-150 minutes later.
--
-- BTS has no passenger itineraries, so we build every connection an airline
-- could sell and then check what actually happened. A connection is MISSED when
-- both flights operated but the passenger had less than `min_transfer_minutes`
-- between landing and the outbound departure (gate doors close ~15 min before).
--
-- Both times are local to the hub (inbound arrival and outbound departure), so
-- no time-zone conversion is needed.

{{ config(materialized='table') }}

{% set min_transfer = var('min_transfer_minutes', 15) %}
{% set sample_pct = var('connection_sample_pct', 10) %}

with flights as (

    select
        flight_id,
        flight_date,
        flight_month,
        airline,
        origin,
        dest,
        route,
        dep_hour,
        day_of_week,
        month,
        is_weekend,
        distance,
        dep_delay,
        arr_delay,
        cancelled,
        diverted,
        prev_leg_arr_delay,
        flight_date
            + make_interval(hours => (crs_dep_time / 100)::int, mins => (crs_dep_time % 100)::int)
                                                    as sched_dep_ts,
        -- arrival is the next calendar day when the clock "goes back" by more than 4h (red-eyes);
        -- smaller backwards steps are westbound time-zone changes on the same day
        flight_date
            + make_interval(hours => (crs_arr_time / 100)::int, mins => (crs_arr_time % 100)::int)
            + case when (crs_arr_time / 100) * 60 + crs_arr_time % 100
                        < (crs_dep_time / 100) * 60 + crs_dep_time % 100 - 240
                   then interval '1 day' else interval '0' end
                                                    as sched_arr_ts
    from {{ ref('fct_flights') }}
    where crs_dep_time is not null and crs_arr_time is not null

),

pairs as (

    select
        inb.flight_id || '>' || outb.flight_id                         as connection_id,
        inb.flight_month,
        inb.flight_date,
        inb.airline,
        inb.dest                                                       as hub,
        inb.origin                                                     as from_airport,
        outb.dest                                                      as to_airport,
        inb.route                                                      as inbound_route,
        outb.route                                                     as outbound_route,
        inb.flight_id                                                  as inbound_flight_id,
        outb.flight_id                                                 as outbound_flight_id,
        extract(hour from inb.sched_arr_ts)::int                       as hub_arr_hour,
        inb.day_of_week,
        inb.month,
        inb.is_weekend,
        inb.distance                                                   as inbound_distance,
        inb.prev_leg_arr_delay                                         as inbound_prev_leg_delay,
        (extract(epoch from outb.sched_dep_ts - inb.sched_arr_ts) / 60)::int
                                                                       as layover_minutes,

        -- known once the inbound flight has pushed back (used by the in-flight model)
        inb.dep_delay                                                  as inbound_dep_delay,

        -- outcome columns: only known after both flights happened
        inb.arr_delay                                                  as inbound_arr_delay,
        outb.dep_delay                                                 as outbound_dep_delay,
        inb.cancelled or inb.diverted                                  as inbound_disrupted,
        outb.cancelled or outb.diverted                                as outbound_disrupted,
        (extract(epoch from
            (outb.sched_dep_ts + make_interval(mins => coalesce(outb.dep_delay, 0)::int))
          - (inb.sched_arr_ts  + make_interval(mins => coalesce(inb.arr_delay, 0)::int))
        ) / 60)::int                                                   as actual_transfer_minutes

    from flights as inb
    join flights as outb
      on  outb.origin  = inb.dest
      and outb.airline = inb.airline
      and outb.flight_date between inb.flight_date and inb.flight_date + 1
      and outb.sched_dep_ts between inb.sched_arr_ts + interval '30 minutes'
                                and inb.sched_arr_ts + interval '150 minutes'
      and outb.dest <> inb.origin                  -- a round trip is not a connection
    {% if sample_pct < 100 %}
    -- deterministic sample of inbound flights, to keep the table small on real data
    where abs(hashtext(inb.flight_id)) % 100 < {{ sample_pct }}
    {% endif %}

)

select
    *,
    case
        when inbound_disrupted                         then 'inbound_cancelled'
        when outbound_disrupted                        then 'outbound_cancelled'
        when actual_transfer_minutes < {{ min_transfer }} then 'missed'
        else 'made'
    end                                                as status,
    not inbound_disrupted and not outbound_disrupted   as both_operated,
    (not inbound_disrupted and not outbound_disrupted
     and actual_transfer_minutes < {{ min_transfer }})  as is_missed
from pairs
