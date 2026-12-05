-- Q5. When an airline is late, whose fault is it? Share of delay minutes by cause,
-- and each airline's late rate compared with the industry that month.
-- Skills: window aggregate without GROUP BY collapse (avg() over), percentages.
-- Note: Postgres round(x, 1) only accepts numeric, so float sums are cast with ::numeric.

select
    airline,
    flight_month,
    round(100 * late_rate, 1)                                               as pct_late,
    round(100 * (late_rate - avg(late_rate) over (partition by flight_month)), 1)
                                                                            as vs_industry_pts,
    round((100 * self_inflicted_share)::numeric, 1)                                    as pct_minutes_airline_caused,
    round((100 * weather_delay_min
          / nullif(carrier_delay_min + weather_delay_min + nas_delay_min
                   + security_delay_min + late_aircraft_delay_min, 0))::numeric, 1)
                                                                            as pct_minutes_weather
from marts.mart_airline_monthly
where flight_month = (select max(flight_month) from marts.mart_airline_monthly)
order by pct_late desc;
