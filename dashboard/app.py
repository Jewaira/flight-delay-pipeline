"""US flight delay dashboard.

    streamlit run dashboard/app.py

Reads only from the dbt marts (never raw data), so every number here goes
through the same tested business rules.
"""
from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import altair as alt
import pandas as pd
import psycopg
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.load import database_url  # noqa: E402

st.set_page_config(page_title="US flight delays", page_icon="✈️", layout="wide")


@st.cache_data(ttl=600)          # re-query at most every 10 minutes
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    with psycopg.connect(database_url()) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    # Postgres NUMERIC arrives as Python Decimal, which charts treat as text. Use floats.
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, Decimal)).any():
            df[col] = df[col].astype(float)
    return df


@st.cache_resource
def connection_artifacts():
    try:
        from ml.connections import load_artifacts
        return {"booking": load_artifacts(feature_set="booking"),
                "inflight": load_artifacts(feature_set="inflight")}
    except FileNotFoundError:
        return None


@st.cache_resource
def model_artifacts():
    try:
        from ml.predict import load_artifacts
        return load_artifacts()
    except FileNotFoundError:
        return None


def pct(x) -> str:
    return "–" if pd.isna(x) else f"{100 * float(x):.1f}%"


# ---------------------------------------------------------------- data
months = query("select distinct flight_month from marts.mart_airline_monthly order by 1 desc")
if months.empty:
    st.warning("No data yet. Load a month (stage 1) and run `dbt build` (stage 2).")
    st.stop()

st.title("✈️ US flight delays")
month = st.sidebar.selectbox("Month", months["flight_month"],
                             format_func=lambda d: pd.Timestamp(d).strftime("%B %Y"))
st.sidebar.caption("Source: US Bureau of Transportation Statistics on-time data. "
                   "A flight is late if it arrives 15+ minutes after schedule.")

airlines = query("select * from marts.mart_airline_monthly where flight_month = %s", (month,))
prev = query("""select sum(flights) as flights,
                       sum(late_rate * flights) / sum(flights) as late_rate
                from marts.mart_airline_monthly
                where flight_month = (select max(flight_month) from marts.mart_airline_monthly
                                      where flight_month < %s)""", (month,))

flights = int(airlines["flights"].sum())
late = float((airlines["late_rate"] * airlines["flights"]).sum() / flights)
cancel = float((airlines["cancel_rate"] * airlines["flights"]).sum() / flights)
prev_late = prev["late_rate"].iloc[0] if not prev.empty else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Flights", f"{flights:,}")
c2.metric("Arrived late", pct(late),
          None if prev_late is None or pd.isna(prev_late) else f"{100 * (late - float(prev_late)):+.1f} pts",
          delta_color="inverse")
c3.metric("Cancelled", pct(cancel))
c4.metric("Airlines", len(airlines))

tab_connect, tab_overview, tab_routes, tab_airlines, tab_airports, tab_predict = st.tabs(
    ["Connection risk", "Overview", "Routes", "Airlines", "Airports by hour", "Check my flight"])

# ---------------------------------------------------------------- overview
with tab_overview:
    daily = query(open(ROOT / "sql/analysis/03_rolling_7day.sql").read())
    daily = daily[pd.to_datetime(daily["flight_date"]).dt.to_period("M")
                  == pd.Timestamp(month).to_period("M")]
    base = alt.Chart(daily).encode(x=alt.X("flight_date:T", title=None))
    chart = (base.mark_bar(opacity=0.35).encode(y=alt.Y("pct_late:Q", title="% late"),
                                                tooltip=["flight_date:T", "flights", "pct_late"])
             + base.mark_line(strokeWidth=3).encode(y="pct_late_7day_avg:Q"))
    st.subheader("Late arrivals by day")
    st.caption("Bars: each day. Line: 7-day rolling average.")
    st.altair_chart(chart, use_container_width=True)

# ---------------------------------------------------------------- routes
with tab_routes:
    min_flights = st.slider("Minimum flights on route", 30, 500, 100, step=10)
    routes = query("""select route, flights, late_rate, late_rate_change, cancel_rate,
                             avg_delay_when_late
                      from marts.mart_route_monthly
                      where flight_month = %s and flights >= %s
                      order by late_rate desc""", (month, min_flights))
    left, right = st.columns(2)
    for col, title, frame in [(left, "Most often late", routes.head(10)),
                              (right, "Most reliable", routes.tail(10).iloc[::-1])]:
        col.subheader(title)
        col.dataframe(
            frame.assign(late=frame["late_rate"].map(pct),
                         change=frame["late_rate_change"].map(
                             lambda x: "–" if pd.isna(x) else f"{100 * float(x):+.1f} pts"),
                         avg_delay=frame["avg_delay_when_late"].map(
                             lambda x: "–" if pd.isna(x) else f"{float(x):.0f} min"))
            [["route", "flights", "late", "change", "avg_delay"]],
            hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- airlines
with tab_airlines:
    st.subheader("Airline scorecard")
    st.dataframe(
        airlines.sort_values("late_rate").assign(
            late=lambda d: d["late_rate"].map(pct), cancelled=lambda d: d["cancel_rate"].map(pct),
            airline_caused=lambda d: d["self_inflicted_share"].map(pct))
        [["airline", "flights", "late", "cancelled", "airline_caused"]],
        hide_index=True, use_container_width=True)
    st.caption("airline_caused = share of delay minutes from the airline itself "
               "(crew, maintenance, late-arriving aircraft) rather than weather or air traffic.")

    causes = airlines.melt(
        id_vars="airline",
        value_vars=["carrier_delay_min", "late_aircraft_delay_min", "nas_delay_min",
                    "weather_delay_min", "security_delay_min"],
        var_name="cause", value_name="minutes")
    causes["cause"] = causes["cause"].str.replace("_delay_min", "").str.replace("_", " ") \
        .replace({"nas": "air traffic system", "carrier": "airline"})
    cause_order = ["airline", "late aircraft", "air traffic system", "weather", "security"]
    st.subheader("Where the delay minutes come from")
    st.altair_chart(
        alt.Chart(causes).mark_bar().encode(
            y=alt.Y("airline:N", title=None),
            x=alt.X("minutes:Q", stack="normalize", title="share of delay minutes",
                    axis=alt.Axis(format="%")),
            color=alt.Color("cause:N", sort=cause_order, title=None,
                            scale=alt.Scale(domain=cause_order,
                                            range=["#1f4e79", "#5b9bd5", "#ed7d31", "#a5a5a5", "#ffc000"]),
                            legend=alt.Legend(orient="top")),
            order=alt.Order("cause_rank:Q"),
            tooltip=["airline", "cause", alt.Tooltip("minutes:Q", format=",.0f")],
        ).transform_calculate(
            cause_rank=f"indexof({cause_order}, datum.cause)"
        ).properties(height=alt.Step(34)),
        use_container_width=True)

# ---------------------------------------------------------------- airports
with tab_airports:
    st.subheader("Chance of arriving late, by departure airport and hour")
    hourly = query("select * from marts.mart_airport_hourly where flights >= 30")
    st.altair_chart(
        alt.Chart(hourly).mark_rect().encode(
            x=alt.X("dep_hour:O", title="scheduled departure hour", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("origin:N", title=None),
            color=alt.Color("late_rate:Q", title="% late", scale=alt.Scale(scheme="orangered"),
                            legend=alt.Legend(format="%")),
            tooltip=["origin", "dep_hour", "flights", alt.Tooltip("late_rate:Q", format=".1%")]),
        use_container_width=True)
    st.caption("Delays build up through the day, so early flights are usually the safest bet. "
               "All months combined.")

# ---------------------------------------------------------------- predict
with tab_predict:
    st.subheader("How likely is my flight to be late?")
    artifacts = model_artifacts()
    if artifacts is None:
        st.info("Train the model first: `python -m ml.train`")
    else:
        from ml.predict import PlannedFlight, predict_proba
        model, tables = artifacts
        options = query("""select airline, origin, dest, avg(distance) as distance
                           from staging.stg_flights group by 1, 2, 3""")
        a, b, c = st.columns(3)
        airline = a.selectbox("Airline", sorted(options["airline"].unique()))
        origin = b.selectbox("From", sorted(options["origin"].unique()))
        dests = sorted(options.loc[options["origin"] == origin, "dest"].unique())
        dest = c.selectbox("To", dests)
        d, h = st.columns(2)
        when = d.date_input("Date", date.today())
        hour = h.slider("Scheduled departure hour", 5, 23, 9)

        route = options[(options["origin"] == origin) & (options["dest"] == dest)]
        distance = float(route["distance"].mean())
        p = predict_proba([PlannedFlight(when, airline, origin, dest, hour, distance)],
                          model, tables)[0]
        typical = tables["overall"]
        st.metric("Chance of arriving 15+ min late", pct(p),
                  f"{100 * (p - typical):+.1f} pts vs a typical flight", delta_color="inverse")

        # Same flight at every hour: shows the user when to book.
        by_hour = pd.DataFrame({"hour": range(5, 24)})
        by_hour["chance_late"] = predict_proba(
            [PlannedFlight(when, airline, origin, dest, hr, distance) for hr in by_hour["hour"]],
            model, tables)
        st.markdown("**Same flight at other times of day**")
        line = alt.Chart(by_hour).mark_line(point=True).encode(
            x=alt.X("hour:O", title="departure hour", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("chance_late:Q", title="chance of late arrival", axis=alt.Axis(format="%")),
            tooltip=["hour", alt.Tooltip("chance_late:Q", format=".1%")])
        picked = alt.Chart(by_hour[by_hour["hour"] == hour]).mark_point(
            size=180, filled=True, color="#d62728").encode(x="hour:O", y="chance_late:Q")
        st.altair_chart((line + picked).properties(height=280), use_container_width=True)
        st.caption("Schedule-only model: uses information known when booking (airline, route, "
                   "date, time). Treat it as a guide, not a guarantee.")

# ---------------------------------------------------------------- connections
with tab_connect:
    st.subheader("Will passengers make their connection?")
    st.caption("A connection is missed when the passenger has under 15 minutes between landing and "
               "the next flight's departure. Built from every same-airline connection of 30-150 minutes "
               "at each hub. All loaded months combined.")
    bands = query("""select hub, layover_band, min(band_start) as band_start,
                            sum(operated) as operated,
                            sum(miss_rate * operated) / nullif(sum(operated), 0) as miss_rate
                     from marts.mart_hub_connections group by 1, 2""")
    if bands.empty:
        st.info("No connections yet: run `dbt build`.")
    else:
        overall = (bands.groupby(["layover_band", "band_start"], as_index=False)
                   .apply(lambda g: pd.Series({"operated": g["operated"].sum(),
                                               "miss_rate": (g["miss_rate"] * g["operated"]).sum()
                                               / g["operated"].sum()}), include_groups=False)
                   .sort_values("band_start"))
        left, right = st.columns([3, 2])
        left.markdown("**Missed connections by scheduled layover (all hubs)**")
        left.altair_chart(
            alt.Chart(overall).mark_bar().encode(
                x=alt.X("layover_band:N", sort=list(overall["layover_band"]), title="scheduled layover (min)",
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("miss_rate:Q", title="missed", axis=alt.Axis(format="%")),
                tooltip=["layover_band", "operated", alt.Tooltip("miss_rate:Q", format=".1%")]),
            use_container_width=True)
        short = (bands[bands["band_start"] < 60].groupby("hub")
                 .apply(lambda g: pd.Series({"connections": int(g["operated"].sum()),
                                             "missed": (g["miss_rate"] * g["operated"]).sum()
                                             / g["operated"].sum()}), include_groups=False)
                 .query("connections >= 50").sort_values("missed", ascending=False).reset_index())
        right.markdown("**Hubs where short connections (<60 min) fail most**")
        right.dataframe(short.assign(missed=short["missed"].map(pct)), hide_index=True,
                        use_container_width=True, height=300)

    st.divider()
    arts = connection_artifacts()
    if arts is None:
        st.info("Train the connection model first: `python -m ml.connections`")
    else:
        from ml.connections import Connection, predict_risk, recommend_layover
        options = query("""select hub, airline, from_airport, to_airport, avg(inbound_distance) as dist
                           from marts.fct_connections group by 1, 2, 3, 4""")
        st.markdown("**Plan a connection**")
        a, b, c, d = st.columns(4)
        hub = a.selectbox("Hub", sorted(options["hub"].unique()), key="cx_hub")
        o = options[options["hub"] == hub]
        airline_c = b.selectbox("Airline", sorted(o["airline"].unique()), key="cx_al")
        o = o[o["airline"] == airline_c]
        frm = c.selectbox("Arriving from", sorted(o["from_airport"].unique()), key="cx_from")
        to = d.selectbox("Continuing to", sorted(o.loc[o["from_airport"] == frm, "to_airport"].unique()),
                         key="cx_to")
        e, f, g = st.columns(3)
        when_c = e.date_input("Date", date.today(), key="cx_date")
        arr_hour = f.slider("Landing hour at hub", 5, 23, 17, key="cx_hour")
        target = g.select_slider("Acceptable miss risk", options=[0.02, 0.03, 0.05, 0.08, 0.10],
                                 value=0.05, format_func=lambda x: f"{x:.0%}", key="cx_target")
        dist = float(o.loc[(o["from_airport"] == frm) & (o["to_airport"] == to), "dist"].mean())
        base = Connection(when_c, hub, airline_c, frm, to, arr_hour, 60, dist)
        booking_model, tables = arts["booking"]
        rec = recommend_layover(base, booking_model, tables, target)
        curve = pd.DataFrame(rec["curve"], columns=["layover", "risk"])
        m1, m2 = st.columns(2)
        m1.metric("Shortest safe layover",
                  f"{rec['recommended_minutes']} min" if rec["recommended_minutes"] else "over 150 min",
                  help=f"Shortest layover with predicted miss risk at or below {target:.0%}")
        m2.metric("Risk with a 45-minute layover", pct(dict(rec["curve"])[45]))
        line = alt.Chart(curve).mark_line(point=True).encode(
            x=alt.X("layover:Q", title="scheduled layover (min)"),
            y=alt.Y("risk:Q", title="chance of missing", axis=alt.Axis(format="%")),
            tooltip=["layover", alt.Tooltip("risk:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"y": [target]})).mark_rule(strokeDash=[6, 4], color="#d62728").encode(y="y:Q")
        st.altair_chart((line + rule).properties(height=260), use_container_width=True)

        st.markdown("**In flight: the inbound flight just left late**")
        h1, h2 = st.columns(2)
        layover_now = h1.slider("Scheduled layover (min)", 30, 150, 50, step=5, key="cx_lay")
        dep_delay = h2.slider("Inbound departed this many minutes late", 0, 120, 30, step=5, key="cx_dd")
        inflight_model, tables_i = arts["inflight"]
        now = Connection(when_c, hub, airline_c, frm, to, arr_hour, layover_now, dist,
                         inbound_dep_delay=dep_delay, inbound_prev_leg_delay=0)
        risk_now = predict_risk([now], inflight_model, tables_i, "inflight")[0]
        level = "High - rebook proactively" if risk_now >= 0.5 else "Elevated - watch" if risk_now >= 0.2 else "Low"
        st.metric("Chance of missing the connection", pct(risk_now), level, delta_color="off")
