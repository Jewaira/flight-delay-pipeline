-- Airline scorecard per month, including WHY flights were late (minutes by cause).

select
    flight_month,
    airline,
    count(*)                                        as flights,
    avg(is_late::int) filter (where completed)      as late_rate,
    avg(cancelled::int)                             as cancel_rate,
    sum(carrier_delay)                              as carrier_delay_min,
    sum(weather_delay)                              as weather_delay_min,
    sum(nas_delay)                                  as nas_delay_min,
    sum(security_delay)                             as security_delay_min,
    sum(late_aircraft_delay)                        as late_aircraft_delay_min,
    -- share of delay minutes the airline itself caused (carrier + knock-on from its own aircraft)
    (sum(carrier_delay) + sum(late_aircraft_delay))
        / nullif(sum(carrier_delay + weather_delay + nas_delay
                     + security_delay + late_aircraft_delay), 0)
                                                    as self_inflicted_share
from {{ ref('stg_flights') }}
group by 1, 2
