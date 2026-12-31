"""Input columns and how they are read: ``InputSchema`` and the DuckDB queries behind ``Rucola.from_duckdb``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import duckdb
    import polars as pl

_VALUES_FIELDS = ("station_id", "date", "value", "parameter")
_STATIONS_FIELDS = ("station_id", "latitude", "longitude")
_PARAMETER = "parameter"  # the only optional column


@dataclass(frozen=True, kw_only=True)
class InputSchema:
    """Names of the columns in your data that hold what rucola needs.

    Each attribute is a column that rucola knows; its value is the name of that
    column in your data. The defaults are rucola's own names, so only the
    columns named differently need to be given. The same schema works with
    ``Rucola.from_duckdb``, ``from_csv`` and ``from_polars``, which rename the
    columns: ``Rucola.values``, ``Rucola.stations`` and error messages about the
    data use rucola's names. An unrelated column that already has one of these
    names is replaced by the mapped one.

    ``from_csv`` and ``from_polars`` match column names exactly. ``from_duckdb``
    ignores case, as DuckDB does, except that without ``parameter_filter`` the
    parameter column under its default name is only read if it is spelled
    ``parameter``.

    See [Input data](../guide/quickstart.md#input-data) for which columns are
    required and which types they can have.

    Parameters
    ----------
    station_id :
        Station identifier, in both the values and the stations table.
    date :
        Date or year of a record, in the values table.
    value :
        Measured value, in the values table.
    latitude :
        Station latitude, in the stations table.
    longitude :
        Station longitude, in the stations table.
    parameter :
        Name of the measured parameter, in the values table. The column is
        optional unless another name than ``"parameter"`` is given.

    Raises
    ------
    ValueError
        If two columns of the same table are mapped to the same name.

    """

    station_id: str = "station_id"
    date: str = "date"
    value: str = "value"
    latitude: str = "latitude"
    longitude: str = "longitude"
    parameter: str = _PARAMETER

    def __post_init__(self) -> None:
        """Reject a column that stands for two things in one table."""
        for f in fields(self):
            name = getattr(self, f.name)
            if not isinstance(name, str) or not name:
                msg = f"InputSchema.{f.name} must be a non-empty column name, got {name!r}."
                raise ValueError(msg)
        _check_distinct({f: getattr(self, f) for f in _VALUES_FIELDS}, "values")
        _check_distinct({f: getattr(self, f) for f in _STATIONS_FIELDS}, "stations")


def _check_distinct(columns: dict[str, str], table: str) -> None:
    for name in columns.values():
        same = [f for f, other in columns.items() if other == name]
        if len(same) > 1:
            msg = f"InputSchema maps {' and '.join(same)} of `{table}` to the same column {name!r}."
            raise ValueError(msg)


def _columns_of(schema: InputSchema, table: str) -> dict[str, str]:
    """Rucola's name of each column of `table` mapped to its name in the data."""
    return {f: getattr(schema, f) for f in (_VALUES_FIELDS if table == "values" else _STATIONS_FIELDS)}


def _check_mapped(found: dict[str, str | None], columns: dict[str, str], table: str, source: str = "") -> None:
    """Raise if a column of `columns` was not found. `source` says where it was looked for."""
    missing = {f: name for f, name in columns.items() if found[f] is None}
    if not missing:
        return
    msg = f"`{table}` is missing required column(s): {sorted(missing.values())}{source}"
    renamed = [f"{f}={name!r}" for f, name in missing.items() if f != name]
    if renamed:
        msg += f" (InputSchema {', '.join(renamed)})"
    raise ValueError(msg)


def _rename_columns(df: pl.DataFrame, schema: InputSchema, table: str) -> pl.DataFrame:
    """Return `df` with the columns of `schema` under rucola's names."""
    columns = _columns_of(schema, table)
    if columns.get(_PARAMETER) == _PARAMETER and _PARAMETER not in df.columns:
        del columns[_PARAMETER]
    _check_mapped({f: name if name in df.columns else None for f, name in columns.items()}, columns, table)
    renames = {name: f for f, name in columns.items() if f != name}
    # Columns that have one of rucola's names but were not chosen to fill it
    shadowed = [f for f in renames.values() if f in df.columns and f not in renames]
    return df.drop(shadowed).rename(renames)


def _table(con: duckdb.DuckDBPyConnection, name: str) -> duckdb.DuckDBPyRelation:
    """Return the table or view `name`, never a Python variable of that name.

    DuckDB reads a variable of the calling Python frames in place of a missing
    table (a replacement scan). A new thread has no frames that hold the
    caller's variables, so the connection's settings need not be changed.
    """
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(con.table, name).result()


def _read_table(
    con: duckdb.DuckDBPyConnection,
    name: str,
    schema: InputSchema,
    table: str,
    parameter_filter: str | None = None,
) -> pl.DataFrame:
    """Read the columns of `schema` from the DuckDB table or view `name`, under rucola's names.

    `table` says which of rucola's tables it is, ``"values"`` or ``"stations"``.
    """
    import duckdb  # noqa: PLC0415

    name = name.strip()
    try:
        relation = _table(con, name)
    except (
        duckdb.BinderException,
        duckdb.CatalogException,
        duckdb.InvalidInputException,  # a missing table that has the name of a variable of the new thread
        duckdb.ParserException,
    ) as e:
        msg = f"`{table}`: cannot read table {name!r}. {e}"
        raise ValueError(msg) from e

    # DuckDB ignores case in column names; an exact match wins
    lower = {c.lower(): c for c in relation.columns}
    columns = _columns_of(schema, table)
    # Unless it is filtered on, the default parameter column is optional and read under its exact name only
    if columns.get(_PARAMETER) == _PARAMETER and parameter_filter is None and _PARAMETER not in relation.columns:
        del columns[_PARAMETER]
    found = {f: c if c in relation.columns else lower.get(c.lower()) for f, c in columns.items()}
    _check_mapped(found, columns, table, f" in table {name!r}")
    selected = {f: c for f, c in found.items() if c is not None}
    _check_distinct(selected, table)

    if parameter_filter is not None:
        parameter = duckdb.ColumnExpression(selected[_PARAMETER])
        # Compared as text, so that a value unknown to an ENUM or numeric column matches nothing
        relation = relation.filter(parameter.cast("VARCHAR") == duckdb.ConstantExpression(parameter_filter))
    df = relation.select(*(duckdb.ColumnExpression(c).alias(f) for f, c in selected.items())).pl()
    if parameter_filter is not None and df.is_empty():
        msg = (
            f"`{table}`: parameter_filter={parameter_filter!r} matches no rows "
            f"in column {selected[_PARAMETER]!r} of table {name!r}."
        )
        raise ValueError(msg)
    return df
