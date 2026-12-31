"""Tests for input cleaning in Rucola: NaN, infinities, dates, ordering and column checks."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import rucola
from tests.conftest import YEARS

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_MISSING_YEAR = 2000


def _with_value(values: pl.DataFrame, station_id: str, value: float | None) -> pl.DataFrame:
    hit = (pl.col("station_id") == station_id) & (pl.col("date") == date(_MISSING_YEAR, 1, 1))
    return values.with_columns(pl.when(hit).then(pl.lit(value, dtype=pl.Float64)).otherwise("value").alias("value"))


@pytest.mark.parametrize("station_id", ["S1", "S2"], ids=["candidate", "neighbor"])
def test_nan_behaves_like_null(values_df: pl.DataFrame, stations_df: pl.DataFrame, station_id: str) -> None:
    """A NaN in the candidate or a neighbor gives the same result as a null."""
    with_nan = _with_value(values_df, station_id, float("nan"))
    before = with_nan.clone()
    nan_result = rucola.Rucola.from_polars(with_nan, stations_df).run()
    null_result = rucola.Rucola.from_polars(_with_value(values_df, station_id, None), stations_df).run()

    assert_frame_equal(nan_result.summary, null_result.summary)
    assert nan_result.station_detections["S1"].group != "UNTESTABLE"
    assert_frame_equal(with_nan, before)


def test_nan_coordinate_is_reported_as_missing(values_df: pl.DataFrame, stations_df: pl.DataFrame) -> None:
    """A NaN coordinate is a missing coordinate."""
    stations = stations_df.with_columns(pl.lit(float("nan")).alias("latitude"))
    with pytest.raises(ValueError, match="null latitude"):
        rucola.Rucola(values_df, stations)


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_infinite_value_raises(values_df: pl.DataFrame, value: float) -> None:
    """Infinite values are rejected."""
    with pytest.raises(ValueError, match="infinite"):
        rucola.Rucola(_with_value(values_df, "S1", value))


def test_all_null_values_are_insufficient(values_df: pl.DataFrame, tmp_path: Path) -> None:
    """A CSV whose value column is entirely empty loads and yields INSUFFICIENT_DATA."""
    path = tmp_path / "values.csv"
    values_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("value")).write_csv(path)
    result = rucola.Rucola.from_csv(path).run()
    assert {d.group for d in result.station_detections.values()} == {"INSUFFICIENT_DATA"}


def test_run_on_empty_values_raises(values_df: pl.DataFrame) -> None:
    """Empty input gives a clear error instead of a TypeError."""
    with pytest.raises(ValueError, match="empty"):
        rucola.Rucola(values_df.clear()).run()


@pytest.mark.parametrize("constructor", [rucola.Rucola, rucola.Rucola.from_polars])
def test_integer_dates_are_years(values_df: pl.DataFrame, constructor: Any) -> None:  # noqa: ANN401
    """An integer date column holds years."""
    values = values_df.with_columns(pl.col("date").dt.year())
    r = constructor(values)
    assert r.values["date"].dt.year().unique().sort().to_list() == YEARS


@pytest.mark.parametrize("bad", [19500101, 0, 20000])
def test_implausible_integer_date_raises(bad: int) -> None:
    """Integers that are not years are not silently reinterpreted."""
    values = pl.DataFrame({"station_id": ["S1"], "date": [bad], "value": [1.0]})
    with pytest.raises(ValueError, match="calendar years"):
        rucola.Rucola.from_polars(values)


def test_float_date_raises() -> None:
    """Float dates are rejected rather than read as days since 1970."""
    values = pl.DataFrame({"station_id": ["S1"], "date": [1950.0], "value": [1.0]})
    with pytest.raises(TypeError, match="date"):
        rucola.Rucola.from_polars(values)


def test_missing_date_raises() -> None:
    """A row without a date is rejected."""
    values = pl.DataFrame({"station_id": ["S1", "S1"], "date": [2000, None], "value": [1.0, 2.0]})
    with pytest.raises(ValueError, match="missing date"):
        rucola.Rucola.from_polars(values)


def test_unsorted_input_gives_same_result(values_df: pl.DataFrame, stations_df: pl.DataFrame) -> None:
    """Row order does not matter."""
    shuffled = values_df.sample(fraction=1.0, shuffle=True, seed=1)
    expected = rucola.Rucola.from_polars(values_df, stations_df).run()
    actual = rucola.Rucola.from_polars(shuffled, stations_df).run()
    assert_frame_equal(actual.summary, expected.summary)


def test_duplicate_dates_still_raise() -> None:
    """Sorting does not hide duplicates."""
    values = pl.DataFrame({"station_id": ["S1"] * 3, "date": [2001, 2000, 2001], "value": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="duplicate dates"):
        rucola.Rucola.from_polars(values)


@pytest.mark.parametrize("table", ["values", "stations"])
def test_from_polars_reports_missing_station_id(values_df: pl.DataFrame, stations_df: pl.DataFrame, table: str) -> None:
    """A missing station_id is reported like any other missing column."""
    frames = {"values": values_df, "stations": stations_df}
    frames[table] = frames[table].drop("station_id")
    with pytest.raises(ValueError, match=rf"`{table}` is missing required column\(s\): \['station_id'\]"):
        rucola.Rucola.from_polars(frames["values"], frames["stations"])


# Polars 2 removed the cast from String to Date, so text dates are parsed by rucola itself.
_TEXT_DATES = ["1990-12-31", "1991-1-5", " 1992-01-01", "1993-01-01 \n", "1994 - 01 - 01", "+1995-01-01"]
_PARSED_DATES = [date(1990, 12, 31), date(1991, 1, 5), *(date(y, 1, 1) for y in range(1992, 1996))]


@pytest.mark.parametrize("dtype", [pl.String, pl.Categorical, pl.Enum(_TEXT_DATES)], ids=["str", "cat", "enum"])
def test_text_dates_are_parsed(dtype: Any) -> None:  # noqa: ANN401
    """ISO dates given as text are read, whatever the string type."""
    values = pl.DataFrame({"station_id": "S1", "date": pl.Series(_TEXT_DATES, dtype=dtype), "value": 1.0})
    for r in (rucola.Rucola(values), rucola.Rucola.from_polars(values)):
        assert r.values["date"].to_list() == _PARSED_DATES


@pytest.mark.parametrize(
    "aggregate",
    [
        rucola.compute_annual_totals,
        rucola.compute_annual_means,
        rucola.compute_monthly_totals,
        rucola.compute_monthly_means,
    ],
)
def test_aggregation_accepts_text_dates(aggregate: Any) -> None:  # noqa: ANN401
    """Aggregating text dates gives the same result as aggregating dates."""
    dates = pl.date_range(date(1990, 1, 1), date(1991, 12, 31), eager=True)
    values = pl.DataFrame({"station_id": "S1", "date": dates, "value": 1.0})
    text = values.with_columns(pl.col("date").dt.strftime("%Y-%m-%d"))
    assert_frame_equal(aggregate(text), aggregate(values))


@pytest.mark.parametrize(
    "bad", ["1990-02-30", "1990-01-01T00:00:00", "1990-01-01 00:00:00", "1990/01/01", "19900101", "1990", ""]
)
def test_invalid_text_date_raises(bad: str) -> None:
    """Text that is not an ISO date, including a date with a time, is rejected."""
    values = pl.DataFrame({"station_id": ["S1", "S1"], "date": ["1989-01-01", bad], "value": [1.0, 2.0]})
    for load in (rucola.Rucola.from_polars, rucola.compute_annual_means):
        with pytest.raises(pl.exceptions.InvalidOperationError, match="date"):
            load(values)


@pytest.mark.parametrize("dates", [["1990-01-01", None], [None, None]], ids=["one", "all"])
def test_null_text_date_is_missing(dates: list[str | None]) -> None:
    """A null among text dates is reported as a missing date."""
    values = pl.DataFrame({"station_id": "S1", "date": pl.Series(dates, dtype=pl.String), "value": 1.0})
    with pytest.raises(ValueError, match="missing date"):
        rucola.Rucola.from_polars(values)


def test_from_csv_parses_dates_that_stay_text(tmp_path: Path) -> None:
    """Dates that the CSV reader leaves as text are parsed."""
    path = tmp_path / "values.csv"
    path.write_text('station_id,date,value\nS1," 1990-01-01 ",1.0\nS1," 1991-01-01 ",2.0\n')
    assert pl.read_csv(path, try_parse_dates=True)["date"].dtype == pl.String
    assert rucola.Rucola.from_csv(path).values["date"].to_list() == [date(1990, 1, 1), date(1991, 1, 1)]


@pytest.mark.parametrize("sql_type", ["VARCHAR", "ENUM ('1990-01-01', '1991-01-01')"], ids=["varchar", "enum"])
def test_from_duckdb_parses_text_dates(sql_type: str, tmp_path: Path) -> None:
    """Text date columns of a DuckDB table are parsed."""
    path = tmp_path / "data.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute(f'CREATE TABLE "values" (station_id VARCHAR, date {sql_type}, value DOUBLE)')
        con.execute("""INSERT INTO "values" VALUES ('S1', '1990-01-01', 1.0), ('S1', '1991-01-01', 2.0)""")
    r = rucola.Rucola.from_duckdb(path, stations_table=None)
    assert r.values["date"].to_list() == [date(1990, 1, 1), date(1991, 1, 1)]
