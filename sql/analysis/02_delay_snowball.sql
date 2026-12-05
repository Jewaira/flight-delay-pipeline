-- Q2. Do delays snowball through the day? If the aircraft's previous flight
-- arrived late, how much more likely is this flight to be late?
-- Skills: using a window-function column (prev_leg_arr_delay, built in fct_flights), CASE buckets.

select
    case
        when prev_leg_arr_delay is null then '1. first flight of the day'
        when prev_leg_arr_delay < 15    then '2. previous leg on time'
        when prev_leg_arr_delay < 60    then '3. previous leg 15-59 min late'
        else                                 '4. previous leg 60+ min late'
    end                                             as previous_leg,
    count(*)                                        as flights,
    round(100 * avg(is_late::int), 1)               as pct_late
from marts.fct_flights
where completed
group by 1
order by 1;
