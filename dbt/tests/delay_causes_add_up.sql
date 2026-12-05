-- BTS splits each late flight's delay into causes. The causes should add up to
-- the arrival delay (small rounding differences allowed). If not, the source changed.
select flight_id, arr_delay,
       carrier_delay + weather_delay + nas_delay + security_delay + late_aircraft_delay as causes_total
from {{ ref('stg_flights') }}
where is_late
  and abs(arr_delay - (carrier_delay + weather_delay + nas_delay + security_delay + late_aircraft_delay)) > 5
