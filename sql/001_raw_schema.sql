-- Raw layer: one row per scheduled flight, exactly as BTS reports it
-- (only renamed to snake_case). We never edit rows here; cleaning and
-- business logic happen later in dbt. Keeping raw data untouched means
-- we can always rebuild everything downstream if a rule changes.

CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.flights (
    flight_date          DATE        NOT NULL,
    year                 SMALLINT    NOT NULL,
    month                SMALLINT    NOT NULL,
    day_of_week          SMALLINT    NOT NULL,   -- 1 = Monday ... 7 = Sunday
    airline              VARCHAR(3)  NOT NULL,   -- e.g. AA, DL, WN
    flight_number        INTEGER     NOT NULL,
    tail_number          VARCHAR(10),
    origin               VARCHAR(3)  NOT NULL,   -- airport code, e.g. JFK
    origin_city          TEXT,
    dest                 VARCHAR(3)  NOT NULL,
    dest_city            TEXT,
    crs_dep_time         SMALLINT,               -- scheduled departure, hhmm local
    dep_time             SMALLINT,               -- actual departure, hhmm local
    dep_delay            REAL,                   -- minutes, negative = early
    crs_arr_time         SMALLINT,
    arr_time             SMALLINT,
    arr_delay            REAL,
    arr_del15            BOOLEAN,                -- arrived 15+ minutes late (the official "delayed" flag)
    cancelled            BOOLEAN     NOT NULL,
    cancellation_code    CHAR(1),                -- A carrier, B weather, C NAS, D security
    diverted             BOOLEAN     NOT NULL,
    distance             REAL,                   -- miles
    carrier_delay        REAL,                   -- minutes of delay by cause (only when arr_del15)
    weather_delay        REAL,
    nas_delay            REAL,
    security_delay       REAL,
    late_aircraft_delay  REAL,
    loaded_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Most queries filter by month or by route, so index those.
CREATE INDEX IF NOT EXISTS flights_year_month_idx ON raw.flights (year, month);
CREATE INDEX IF NOT EXISTS flights_route_idx      ON raw.flights (origin, dest);
