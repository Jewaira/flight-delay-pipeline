"""Runs the Streamlit app headlessly against a real database.
Skipped unless DASHBOARD_TEST_DATABASE_URL points at a loaded, dbt-built database."""
import os

import pytest

URL = os.environ.get("DASHBOARD_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="DASHBOARD_TEST_DATABASE_URL not set")


def test_dashboard_renders_every_tab(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("DATABASE_URL", URL)
    at = AppTest.from_file("../dashboard/app.py", default_timeout=60).run()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Connection risk", "Overview", "Routes", "Airlines",
                                          "Airports by hour", "Check my flight"]
    labels = [m.label for m in at.metric]
    assert "Flights" in labels and "Arrived late" in labels


def test_changing_month_and_hour_still_works(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("DATABASE_URL", URL)
    at = AppTest.from_file("../dashboard/app.py", default_timeout=60).run()
    at.sidebar.selectbox[0].select_index(len(at.sidebar.selectbox[0].options) - 1).run()
    assert not at.exception, at.exception
    if at.slider:            # predict tab present when a model has been trained
        at.slider[-1].set_value(21).run()
        assert not at.exception, at.exception
