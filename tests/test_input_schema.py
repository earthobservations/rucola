"""Tests for InputSchema and for reading from DuckDB files and connections."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date
from typing import TYPE_CHECKING, Any

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import rucola
from rucola import InputSchema, Rucola

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit

_SCHEMA = InputSchema(station_id="id", date="year", value="rr", latitude="lat", longitude="lon", parameter="element")


def _custom(values: pl.DataFrame, stations: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Rename the fixtures to `_SCHEMA`, and add unrelated columns that have rucola's names."""
    values = values.rename({"station_id": "id", "date": "year", "value": "rr", "parameter": "element"})
    values = values.with_columns(value=pl.lit("unrelated"), station_id=pl.lit("x"), parameter=pl.col("rr"))
    stations = stations.rename({"station_id": "id", "latitude": "lat", "longitude": "lon"})
    return values, stations.with_columns(latitude=pl.lit("unrelated"))


def _create(con: duckdb.DuckDBPyConnection, name: str, df: pl.DataFrame) -> None:
    con.register("frame", df)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")  # noqa: S608
    con.unregister("frame")


@pytest.fixture
def con(values_df: pl.DataFrame, stations_df: pl.DataFrame) -> Iterator[duckdb.DuckDBPyConnection]:
    """In-memory database holding the fixtures as `values` and `stations`."""
    with duckdb.connect() as connection:
        _create(connection, '"values"', values_df)
        _create(connection, "stations", stations_df)
        yield connection


def _assert_same(actual: Rucola, expected: Rucola) -> None:
    assert_frame_equal(actual.values.select("station_id", "date", "value"), expected.values.drop("parameter"))
    assert_frame_equal(actual.stations.select("station_id", "latitude", "longitude"), expected.stations)


@pytest.fixture
def expected(values_df: pl.DataFrame, stations_df: pl.DataFrame) -> Rucola:
    """Load the fixtures without a schema."""
    return Rucola.from_polars(values_df, stations_df)


@pytest.mark.parametrize("source", ["polars", "csv", "duckdb_file", "duckdb_connection"])
def test_custom_schema(
    source: str, values_df: pl.DataFrame, stations_df: pl.DataFrame, expected: Rucola, tmp_path: Path
) -> None:
    """Every constructor reads renamed columns and ignores unrelated ones that have rucola's names."""
    values, stations = _custom(values_df, stations_df)
    if source == "polars":
        r = Rucola.from_polars(values, stations, schema=_SCHEMA)
    elif source == "csv":
        values.write_csv(tmp_path / "v.csv")
        stations.write_csv(tmp_path / "s.csv")
        r = Rucola.from_csv(tmp_path / "v.csv", tmp_path / "s.csv", schema=_SCHEMA)
    else:
        path = tmp_path / "data.duckdb"
        with duckdb.connect(str(path)) as connection:
            _create(connection, '"values"', values)
            _create(connection, "stations", stations)
            if source == "duckdb_connection":
                r = Rucola.from_duckdb(connection, schema=_SCHEMA)
        if source == "duckdb_file":
            r = Rucola.from_duckdb(path, schema=_SCHEMA)
    _assert_same(r, expected)
    assert r.values["parameter"].unique().to_list() == ["precip"]
    assert r.parameter == "unspecified"
    assert_frame_equal(r.run().normalize().summary, expected.run().normalize().summary)


def test_swapped_names() -> None:
    """Columns can swap names."""
    values = pl.DataFrame({"station_id": ["A"], "value": [date(2000, 1, 1)], "date": [1.0]})
    r = Rucola.from_polars(values, schema=InputSchema(date="value", value="date"))
    assert r.values.to_dicts() == [{"station_id": "A", "value": 1.0, "date": date(2000, 1, 1)}]


@pytest.mark.parametrize("dates", [[2000, 2001], ["2000-01-01", "2001-01-01"]], ids=["years", "text"])
def test_date_rules_apply_to_renamed_columns(dates: list[Any]) -> None:
    """Renamed date columns are read by the same rules, by all three constructors."""
    values = pl.DataFrame({"station_id": "A", "when": dates, "value": 1.0})
    schema = InputSchema(date="when")
    with duckdb.connect() as connection:
        _create(connection, '"values"', values)
        loaded = [
            Rucola.from_polars(values, schema=schema),
            Rucola.from_duckdb(connection, stations_table=None, schema=schema),
        ]
    for r in loaded:
        assert r.values["date"].to_list() == [date(2000, 1, 1), date(2001, 1, 1)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"value": "date"}, "date and value of `values` to the same column 'date'"),
        ({"station_id": "parameter"}, "station_id and parameter of `values`"),
        ({"latitude": "x", "longitude": "x"}, "latitude and longitude of `stations`"),
        ({"value": ""}, "InputSchema.value must be a non-empty column name"),
        ({"date": None}, "InputSchema.date must be a non-empty column name"),
    ],
)
def test_invalid_schema(kwargs: dict[str, Any], message: str) -> None:
    """A column cannot stand for two things in one table."""
    with pytest.raises(ValueError, match=message):
        InputSchema(**kwargs)


def test_schema_is_frozen_and_may_share_names_between_tables() -> None:
    """The two tables are independent, and a schema cannot be changed."""
    schema = InputSchema(value="x", latitude="x")
    with pytest.raises(FrozenInstanceError):
        schema.value = "y"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (InputSchema(value="rr"), r"`values` is missing required column\(s\): \['rr'\].*InputSchema value='rr'"),
        (InputSchema(parameter="element"), r"`values` is missing required column\(s\): \['element'\]"),
        (InputSchema(latitude="lat"), r"`stations` is missing required column\(s\): \['lat'\]"),
    ],
)
def test_missing_column(
    schema: InputSchema,
    message: str,
    con: duckdb.DuckDBPyConnection,
    values_df: pl.DataFrame,
    stations_df: pl.DataFrame,
) -> None:
    """Missing columns are reported with the table, the column and the schema field."""
    with pytest.raises(ValueError, match=message):
        Rucola.from_polars(values_df, stations_df, schema=schema)
    with pytest.raises(ValueError, match=message.replace(r"\]", r"\] in table '(values|stations)'")):
        Rucola.from_duckdb(con, schema=schema)


# ── DuckDB connections ───────────────────────────────────────────────────────


def test_connection_is_only_read_and_stays_open(con: duckdb.DuckDBPyConnection, expected: Rucola) -> None:
    """A given connection stays open with its tables and settings as they were."""
    tables = con.execute("SHOW TABLES").fetchall()
    settings = con.execute("SELECT * FROM duckdb_settings()").fetchall()
    _assert_same(Rucola.from_duckdb(con), expected)
    with pytest.raises(ValueError, match="cannot read table"):
        Rucola.from_duckdb(con, values_table="nope")
    assert con.execute("SHOW TABLES").fetchall() == tables
    assert con.execute("SELECT * FROM duckdb_settings()").fetchall() == settings


def test_locked_configuration(con: duckdb.DuckDBPyConnection, expected: Rucola) -> None:
    """A connection whose configuration is locked can be read."""
    con.execute("SET lock_configuration = true")
    _assert_same(Rucola.from_duckdb(con), expected)
    with pytest.raises(ValueError, match="cannot read table 'nope'"):
        Rucola.from_duckdb(con, values_table="nope")


def test_unfetched_result_is_not_discarded(con: duckdb.DuckDBPyConnection) -> None:
    """DuckDB refuses to work on a connection with a pending result, which therefore survives."""
    con.execute("SELECT * FROM range(3)")
    with pytest.raises(duckdb.Error, match="unfinished result"):
        Rucola.from_duckdb(con)
    assert con.fetchall() == [(0,), (1,), (2,)]


def test_open_transaction(con: duckdb.DuckDBPyConnection) -> None:
    """Uncommitted rows are read, and a failed load does not abort the transaction."""
    con.execute("BEGIN")
    con.execute("""INSERT INTO stations VALUES ('new', 50.0, 10.0)""")
    assert "new" in Rucola.from_duckdb(con).stations["station_id"]
    with pytest.raises(ValueError, match="nope"):
        Rucola.from_duckdb(con, values_table="nope")
    with pytest.raises(ValueError, match="nope"):
        Rucola.from_duckdb(con, schema=InputSchema(value="nope"))
    with pytest.raises(ValueError, match="nope"):
        Rucola.from_duckdb(con, parameter_filter="nope")
    assert con.execute("SELECT count(*) FROM stations WHERE station_id = 'new'").fetchall() == [(1,)]


@pytest.mark.parametrize("scan_all_frames", [False, True])
@pytest.mark.parametrize("name", ["nostations", "main.nostations", "stations_df", "self"])
def test_python_variables_are_not_read_as_tables(
    con: duckdb.DuckDBPyConnection,
    name: str,
    scan_all_frames: bool,  # noqa: FBT001
    stations_df: pl.DataFrame,
) -> None:
    """A missing table is reported even if a Python variable has its name."""
    con.execute(f"SET python_scan_all_frames = {scan_all_frames}")
    nostations = stations_df
    with pytest.raises(ValueError, match=rf"`stations`: cannot read table '{name}'"):
        Rucola.from_duckdb(con, stations_table=name)
    assert nostations is stations_df


def test_registered_frame_and_temporary_table(values_df: pl.DataFrame, stations_df: pl.DataFrame) -> None:
    """Objects that exist only on this connection are read."""
    with duckdb.connect() as connection:
        connection.register("obs", values_df)
        connection.register("frame", stations_df)
        connection.execute("CREATE TEMP TABLE sites AS SELECT * FROM frame")
        r = Rucola.from_duckdb(connection, values_table="obs", stations_table="sites")
    assert r.n_stations == len(stations_df)


@pytest.mark.parametrize("file_format", ["parquet", "csv"])
def test_views_over_files(
    file_format: str, values_df: pl.DataFrame, stations_df: pl.DataFrame, expected: Rucola, tmp_path: Path
) -> None:
    """Views over Parquet and CSV files are read."""
    getattr(values_df, f"write_{file_format}")(tmp_path / f"v.{file_format}")
    getattr(stations_df, f"write_{file_format}")(tmp_path / f"s.{file_format}")
    with duckdb.connect() as connection:
        connection.execute(f"CREATE VIEW obs AS SELECT * FROM '{tmp_path}/v.{file_format}'")  # noqa: S608
        connection.execute(f"CREATE VIEW sites AS SELECT * FROM '{tmp_path}/s.{file_format}'")  # noqa: S608
        _assert_same(Rucola.from_duckdb(connection, values_table="obs", stations_table="sites"), expected)


@pytest.mark.parametrize(
    ("create", "name"),
    [
        ("main.obs", "main.obs"),
        ("main.obs", "MAIN.OBS"),
        ("main.obs", "memory.main.obs"),
        ('"my schema"."my obs"', "my schema.my obs"),
        ('"my schema"."my obs"', '"my schema"."my obs"'),
        ("other.main.obs", "other.obs"),
        ("other.sch.obs", "other.sch.obs"),
        ('"my obs"', "my obs"),
        ('"my obs"', '"my obs"'),
        ('"obs.v2"', '"obs.v2"'),
        ('"o""bs"', 'o"bs'),
        ('"select"', "select"),
    ],
)
def test_table_names(create: str, name: str, con: duckdb.DuckDBPyConnection, expected: Rucola) -> None:
    """Qualified names, attached databases and names that need quoting are read."""
    con.execute('CREATE SCHEMA "my schema"')
    con.execute("ATTACH ':memory:' AS other")
    con.execute("CREATE SCHEMA other.sch")
    con.execute(f'CREATE TABLE {create} AS SELECT * FROM "values"')  # noqa: S608
    _assert_same(Rucola.from_duckdb(con, values_table=name), expected)


@pytest.mark.parametrize(
    "name",
    ["read_parquet('x')", 'values; DROP TABLE "values"', ""],
    ids=["function", "injection", "empty"],
)
def test_table_name_is_not_sql(name: str, con: duckdb.DuckDBPyConnection) -> None:
    """A table name is never run as SQL."""
    with pytest.raises(ValueError, match="`values`: cannot read table"):
        Rucola.from_duckdb(con, values_table=name)
    assert con.execute('SELECT count(*) FROM "values"').fetchall() != [(0,)]


def test_ambiguous_table_name(con: duckdb.DuckDBPyConnection) -> None:
    """A name that could mean an attached database or a schema is reported."""
    con.execute("ATTACH ':memory:' AS twice")
    con.execute("CREATE SCHEMA memory.twice")
    with pytest.raises(ValueError, match="Ambiguous"):
        Rucola.from_duckdb(con, values_table="twice.obs")


def test_column_names_need_quoting_and_ignore_case(values_df: pl.DataFrame) -> None:
    """Column names are identifiers, matched as DuckDB matches them."""
    values = values_df.rename({"station_id": "Station ID", "date": "ye.ar", "value": 'v"al'})
    with duckdb.connect() as connection:
        _create(connection, '"values"', values)
        schema = InputSchema(station_id="station id", date="ye.ar", value='V"AL')
        r = Rucola.from_duckdb(connection, stations_table=None, schema=schema)
        assert r.values.columns == ["station_id", "date", "value", "parameter"]
        same = InputSchema(station_id="Station ID", date="ye.ar", value="YE.AR")
        with pytest.raises(ValueError, match=r"date and value of `values` to the same column 'ye\.ar'"):
            Rucola.from_duckdb(connection, schema=same)


def test_file_is_read_only_and_closed(tmp_path: Path, con: duckdb.DuckDBPyConnection) -> None:
    """A file opened by rucola is closed again, so that it can be opened for writing."""
    path = tmp_path / "data.duckdb"
    con.execute(f"ATTACH '{path}' AS f")
    con.execute('CREATE TABLE f."values" AS SELECT * FROM "values"')
    con.execute("DETACH f")
    Rucola.from_duckdb(str(path), stations_table=None)
    with duckdb.connect(str(path)) as connection:
        connection.execute('DELETE FROM "values"')


def test_missing_file_is_not_created(tmp_path: Path) -> None:
    """A wrong path is an error and does not create an empty database."""
    path = tmp_path / "typo.duckdb"
    with pytest.raises(duckdb.IOException, match="database does not exist"):
        Rucola.from_duckdb(path)
    assert not path.exists()


def test_relation_is_not_accepted(con: duckdb.DuckDBPyConnection) -> None:
    """Only paths and connections are accepted."""
    with pytest.raises(TypeError, match="PathLike"):
        Rucola.from_duckdb(con.table("stations"))  # ty: ignore[invalid-argument-type]


# ── parameter filter ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("sql_type", ["VARCHAR", "ENUM ('precip', 'temp')"], ids=["varchar", "enum"])
def test_parameter_filter(sql_type: str, con: duckdb.DuckDBPyConnection, expected: Rucola) -> None:
    """Only the rows of the parameter are loaded, and it becomes the label."""
    con.execute(f'ALTER TABLE "values" ALTER parameter TYPE {sql_type}')
    con.execute("""INSERT INTO "values" SELECT station_id, date, value + 1, 'temp' FROM "values" """)
    with pytest.raises(ValueError, match="multiple parameters"):
        Rucola.from_duckdb(con)
    r = Rucola.from_duckdb(con, parameter_filter="precip")
    _assert_same(r, expected)
    assert r.parameter == "precip"
    assert Rucola.from_duckdb(con, "rain", parameter_filter="precip").parameter == "rain"
    for unknown in ("snow", "x' OR '1'='1"):
        with pytest.raises(ValueError, match="matches no rows in column 'parameter' of table 'values'"):
            Rucola.from_duckdb(con, parameter_filter=unknown)


def test_parameter_label_selects_nothing(con: duckdb.DuckDBPyConnection) -> None:
    """`parameter` stays a pure label."""
    assert Rucola.from_duckdb(con, parameter="temperature").parameter == "temperature"


def test_parameter_column_in_another_case(con: duckdb.DuckDBPyConnection) -> None:
    """A column `Parameter` is only read when it is filtered on or named in the schema."""
    con.execute('ALTER TABLE "values" RENAME parameter TO "Parameter"')
    con.execute('UPDATE "values" SET "Parameter" = station_id')
    assert "parameter" not in Rucola.from_duckdb(con).values.columns
    assert Rucola.from_duckdb(con, parameter_filter="S1").values["station_id"].unique().to_list() == ["S1"]
    with pytest.raises(ValueError, match="multiple parameters"):
        Rucola.from_duckdb(con, schema=InputSchema(parameter="PARAMETER"))


def test_table_names_are_stripped(con: duckdb.DuckDBPyConnection, expected: Rucola) -> None:
    """Whitespace around a table name is ignored."""
    _assert_same(Rucola.from_duckdb(con, values_table=" values\n", stations_table="\tstations "), expected)


def test_parameter_filter_with_schema(con: duckdb.DuckDBPyConnection) -> None:
    """The filter uses the parameter column of the schema."""
    con.execute('ALTER TABLE "values" RENAME parameter TO element')
    r = rucola.Rucola.from_duckdb(con, schema=InputSchema(parameter="element"), parameter_filter="precip")
    assert r.values["parameter"].unique().to_list() == ["precip"]


def test_parameter_filter_without_column(con: duckdb.DuckDBPyConnection) -> None:
    """Filtering needs a parameter column."""
    con.execute('ALTER TABLE "values" DROP parameter')
    with pytest.raises(ValueError, match=r"`values` is missing required column\(s\): \['parameter'\] in table"):
        Rucola.from_duckdb(con, parameter_filter="precip")
    assert "parameter" not in Rucola.from_duckdb(con).values.columns
