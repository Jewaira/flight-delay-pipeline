-- Fact table: one row per flight, plus context that needs a window function.
-- This is the table the ML model trains on in stage 4.

with flights as (

    select * from {{ ref('stg_flights') }}

),

with_history as (

    select
        *,
        -- How late was this same aircraft on its previous flight that day?
        -- Delays travel with the plane, so this is a strong signal.
        lag(arr_delay) over (
            partition by tail_number, flight_date
            order by crs_dep_time
        )                                               as prev_leg_arr_delay,

        -- How many flights has this aircraft already flown today?
        row_number() over (
            partition by tail_number, flight_date
            order by crs_dep_time
        ) - 1                                           as legs_before_today

    from flights

)

select * from with_history
