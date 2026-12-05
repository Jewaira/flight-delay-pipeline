-- Staging: one clean row per flight with the business rules applied in ONE place.
-- Every mart reads from here, so "what counts as late" is defined exactly once.

with source as (

    select * from {{ source('raw', 'flights') }}

),

renamed as (

    select
        -- a stable id: the same flight always gets the same key
        md5(concat_ws('|', flight_date, airline, flight_number, origin, dest, crs_dep_time))
                                                    as flight_id,
        flight_date,
        year,
        month,
        date_trunc('month', flight_date)::date      as flight_month,
        day_of_week,
        day_of_week in (6, 7)                       as is_weekend,
        airline,
        flight_number,
        tail_number,
        origin,
        dest,
        origin || '-' || dest                       as route,
        crs_dep_time,
        crs_arr_time,
        crs_dep_time / 100                          as dep_hour,      -- 0-23, scheduled
        case
            when crs_dep_time / 100 < 6  then 'night'
            when crs_dep_time / 100 < 12 then 'morning'
            when crs_dep_time / 100 < 18 then 'afternoon'
            else 'evening'
        end                                         as dep_period,
        dep_delay,
        arr_delay,
        distance,
        cancelled,
        cancellation_code,
        case cancellation_code
            when 'A' then 'carrier'
            when 'B' then 'weather'
            when 'C' then 'air traffic system'
            when 'D' then 'security'
        end                                         as cancellation_reason,
        diverted,

        -- Official BTS definition: arrived 15+ minutes after schedule.
        -- Cancelled/diverted flights never "arrived", so they are not late or on time.
        case
            when cancelled then 'cancelled'
            when diverted  then 'diverted'
            when arr_del15 then 'late'
            else 'on_time'
        end                                         as status,
        coalesce(arr_del15, false)                  as is_late,
        not cancelled and not diverted              as completed,

        coalesce(carrier_delay, 0)                  as carrier_delay,
        coalesce(weather_delay, 0)                  as weather_delay,
        coalesce(nas_delay, 0)                      as nas_delay,
        coalesce(security_delay, 0)                 as security_delay,
        coalesce(late_aircraft_delay, 0)            as late_aircraft_delay

    from source

)

select * from renamed
