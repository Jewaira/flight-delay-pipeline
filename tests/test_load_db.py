"""Integration tests: need a real Postgres. Skipped unless TEST_DATABASE_URL is set
(CI sets it with a Postgres service container)."""
import os
import zipfile

import psycopg
import pytest

from pipeline.load import load_file
from scripts.make_sample_data import make_month

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture
def db():
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS raw CASCADE")
    yield URL


def count(url, where="TRUE"):
    with psycopg.connect(url) as conn:
        return conn.execute(f"SELECT count(*) FROM raw.flights WHERE {where}").fetchone()[0]


def test_load_csv(db, tmp_path):
    f = tmp_path / "jan.csv"
    make_month(2024, 1, 300).to_csv(f, index=False)
    result = load_file(f, db)
    assert result["inserted"] == 300 and count(db) == 300


def test_loading_twice_does_not_duplicate(db, tmp_path):
    f = tmp_path / "jan.csv"
    make_month(2024, 1, 300).to_csv(f, index=False)
    load_file(f, db)
    second = load_file(f, db)
    assert second["deleted"] == 300
    assert count(db) == 300


def test_reloading_one_month_leaves_others_alone(db, tmp_path):
    jan, feb = tmp_path / "jan.csv", tmp_path / "feb.csv"
    make_month(2024, 1, 300).to_csv(jan, index=False)
    make_month(2024, 2, 200).to_csv(feb, index=False)
    load_file(jan, db)
    load_file(feb, db)
    load_file(jan, db)
    assert count(db, "month = 1") == 300 and count(db, "month = 2") == 200


def test_load_zip_like_bts(db, tmp_path):
    csv = tmp_path / "On_Time_2024_3.csv"
    make_month(2024, 3, 100).to_csv(csv, index=False)
    z = tmp_path / "On_Time_2024_3.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(csv, csv.name)
        zf.writestr("readme.html", "<html></html>")
    assert load_file(z, db)["inserted"] == 100
