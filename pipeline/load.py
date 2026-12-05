"""Load a BTS on-time file (CSV or the monthly ZIP) into raw.flights.

Usage:
    python -m pipeline.load data/On_Time_..._2024_1.zip

Loading is idempotent: if a month is already in the table, its rows are
deleted and replaced inside one transaction. Running the same file twice
gives the same result instead of duplicate rows, which matters once
Airflow starts retrying failed runs.
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv

from pipeline.transform import RAW_COLUMNS, clean, months_in

SCHEMA_SQL = Path(__file__).resolve().parent.parent / "sql" / "001_raw_schema.sql"


def database_url() -> str:
    load_dotenv()
    return os.environ.get("DATABASE_URL", "postgresql://flights:flights@localhost:5432/flights")


def read_bts_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"no CSV inside {path.name}")
            with zf.open(csv_names[0]) as fh:
                return pd.read_csv(fh, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_SQL.read_text())


def copy_rows(conn: psycopg.Connection, df: pd.DataFrame) -> int:
    """COPY is the fast path into Postgres: far quicker than row-by-row INSERTs
    for the ~500k flights in a typical month."""
    buf = io.StringIO()
    df[RAW_COLUMNS].to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    cols = ", ".join(RAW_COLUMNS)
    with conn.cursor() as cur:
        with cur.copy(f"COPY raw.flights ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
            while chunk := buf.read(1 << 20):
                cp.write(chunk)
    return len(df)


def load_file(path: str | Path, url: str | None = None) -> dict:
    df = clean(read_bts_file(path))
    months = months_in(df)
    with psycopg.connect(url or database_url()) as conn:   # one transaction
        ensure_schema(conn)
        deleted = 0
        for year, month in months:
            cur = conn.execute(
                "DELETE FROM raw.flights WHERE year = %s AND month = %s", (year, month)
            )
            deleted += cur.rowcount
        inserted = copy_rows(conn, df)
    return {"file": str(path), "months": months, "deleted": deleted, "inserted": inserted}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    for f in args.files:
        print(load_file(f))


if __name__ == "__main__":
    main()
