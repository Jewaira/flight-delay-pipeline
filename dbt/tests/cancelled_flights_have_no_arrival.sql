-- A cancelled flight never arrived, so it cannot have an arrival delay.
select flight_id, arr_delay
from {{ ref('stg_flights') }}
where cancelled and arr_delay is not null
