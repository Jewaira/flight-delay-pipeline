import pandas as pd
import pytest

from pipeline.download import bts_url
from pipeline.transform import RAW_COLUMNS, SchemaError, clean, months_in
from scripts.make_sample_data import make_month


@pytest.fixture
def bts():
    return make_month(2024, 1, rows=500)


def test_clean_keeps_only_our_columns(bts):
    out = clean(bts)
    assert list(out.columns) == RAW_COLUMNS
    assert len(out) == 500


def test_flags_become_booleans_and_unknown_stays_null(bts):
    out = clean(bts)
    assert out["cancelled"].dtype == "boolean"
    # cancelled flights have no arrival, so "was it late?" is unknown, not False
    assert out.loc[out["cancelled"], "arr_del15"].isna().all()


def test_midnight_2400_becomes_0():
    df = make_month(2024, 1, rows=5)
    df.loc[0, "CRSDepTime"] = 2400
    assert clean(df).loc[0, "crs_dep_time"] == 0


def test_blank_strings_become_null():
    df = make_month(2024, 1, rows=5)
    df["CancellationCode"] = ""
    assert clean(df)["cancellation_code"].isna().all()


def test_missing_columns_raise_clear_error(bts):
    with pytest.raises(SchemaError, match="Origin"):
        clean(bts.drop(columns=["Origin"]))


def test_rows_without_route_are_dropped(bts):
    bts.loc[:9, "Origin"] = None
    assert len(clean(bts)) == 490


def test_months_in():
    df = pd.concat([make_month(2024, 1, 50), make_month(2024, 2, 50)])
    assert months_in(clean(df)) == [(2024, 1), (2024, 2)]


def test_bts_url():
    assert bts_url(2024, 3).endswith("_2024_3.zip")
    with pytest.raises(ValueError):
        bts_url(2024, 13)
