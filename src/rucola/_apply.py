"""Apply the corrections of a homogenization to the data behind the annual series."""

from __future__ import annotations

import math
import warnings
from datetime import MAXYEAR, MINYEAR, date, datetime
from itertools import pairwise
from numbers import Real
from typing import TYPE_CHECKING, get_args

import polars as pl

from rucola._algorithms import CorrectionMode, apply_correction
from rucola._preprocessing import _check_columns, _clean_dates, _clean_values

if TYPE_CHECKING:
    from collections.abc import Mapping

    from rucola._results import HomogenizationResult, StationResult

_SAMPLE_SIZE = 5
_TOLERANCE = 1e-6  # rounding alone differs by far less


def apply_corrections(
    result: HomogenizationResult,
    values: pl.DataFrame,
    break_dates: Mapping[str, Mapping[int, date]] | None,
    mode: CorrectionMode | None,
) -> pl.DataFrame:
    """Return `values` corrected; see :meth:`~rucola.HomogenizationResult.apply_to`."""
    if isinstance(values, pl.LazyFrame):
        msg = "`values` is a LazyFrame; apply_to needs a DataFrame. Call .collect() first."
        raise TypeError(msg)
    passed, mode = mode, _resolve_mode(result, mode)
    _check_columns(values, frozenset({"station_id", "date", "value"}), "values")
    if "parameter" in values.columns:
        parameters = values["parameter"].drop_nulls().unique().sort().to_list()
        if len(parameters) > 1:
            msg = (
                f"`values` contains multiple parameters: {parameters!r}. The result holds the corrections of one; "
                "filter to that parameter first."
            )
            raise ValueError(msg)
        if result.parameter != "unspecified" and parameters and str(parameters[0]) != result.parameter:
            warnings.warn(
                f"apply_to: the result is for parameter {result.parameter!r}, but `values` holds "
                f"{str(parameters[0])!r}. If it is the same parameter under another name, pass "
                "values.drop('parameter') to avoid this warning.",
                stacklevel=3,
            )
    days = _resolve_break_dates(result, break_dates or {})
    if result.mode is None and passed is not None:
        _check_mode_against_annual(result, passed)
    cleaned = _clean_dates(_clean_values(values))

    # One row per corrected station: (until_0, factor_0, until_1, factor_1, ...)
    rows: dict[str, list[tuple[date, float]]] = {}
    for sid, station in result.station_results.items():
        pairs = [(days[sid][c.break_year], _check_factor(sid, c.factor, mode)) for c in station.corrections]
        if pairs:
            rows[sid] = pairs
    depth = max(map(len, rows.values()), default=0)
    columns: dict[str, pl.Series] = {"_sid": pl.Series(list(rows), dtype=pl.String)}
    for i in range(depth):
        nth = [pairs[i] if i < len(pairs) else (None, None) for pairs in rows.values()]
        columns[f"_until_{i}"] = pl.Series([until for until, _ in nth], dtype=pl.Date)
        columns[f"_factor_{i}"] = pl.Series([factor for _, factor in nth], dtype=pl.Float64)

    frame = cleaned.select(
        pl.col("station_id").cast(pl.String).alias("_sid"),
        pl.col("date").dt.date().alias("_day"),
        pl.col("value").cast(pl.Float64),
    )
    _warn_unknown_stations(frame["_sid"], result)

    # One term per correction, each using the value once, so that the run time stays linear
    value = pl.col("value")
    for i in range(depth):
        # A missing correction has a null date, which compares as null and takes the neutral term
        term = pl.when(pl.col("_day") < pl.col(f"_until_{i}")).then(pl.col(f"_factor_{i}"))
        value = value * term.otherwise(1.0) if mode == "ratio" else value + term.otherwise(0.0)

    dtype = values["value"].dtype
    return values.with_columns(
        frame.join(pl.DataFrame(columns), on="_sid", how="left", maintain_order="left")
        .select(value.cast(dtype if dtype.is_float() else pl.Float64).alias("value"))
        .to_series()
    )


def _resolve_mode(result: HomogenizationResult, mode: CorrectionMode | None) -> CorrectionMode:
    """Return the correction mode of the result, or the one passed for a result without it."""
    modes = get_args(CorrectionMode)
    if mode is not None and mode not in modes:
        msg = f"mode must be one of {modes}, got {mode!r}."
        raise ValueError(msg)
    in_config = (result.run_config or {}).get("mode")
    recorded = result.mode or in_config
    if mode is not None and recorded is not None and mode != recorded:
        msg = f"mode={mode!r} contradicts the result, which was computed with mode={recorded!r}."
        raise ValueError(msg)
    resolved = result.mode or mode
    if resolved not in modes:
        hint = f" Its run_config records mode={in_config!r}." if in_config else ""
        msg = (
            "This result does not record its correction mode (for example because an earlier rucola version "
            f"saved it).{hint} Pass mode='ratio' or mode='difference', whichever run() used."
        )
        raise ValueError(msg)
    return resolved


def _check_mode_against_annual(result: HomogenizationResult, mode: CorrectionMode) -> None:
    """Raise if the annual series show that the corrections were computed in the other mode.

    Only a station that the other mode reproduces and `mode` does not counts, so
    a series that cannot be checked, or that neither mode explains, is accepted.
    """
    other: CorrectionMode = "difference" if mode == "ratio" else "ratio"
    for sid, station in result.station_results.items():
        if not _reproduces(station, mode) and _reproduces(station, other):
            msg = (
                f"mode={mode!r} is wrong for this result: the corrections of station {sid!r} give its corrected "
                f"annual series only with mode={other!r}."
            )
            raise ValueError(msg)


def _reproduces(station: StationResult, mode: CorrectionMode) -> bool:
    """Whether the corrections applied to the original annual series give the corrected one."""
    original, corrected, years = station.annual_original, station.annual_corrected, station.years
    if not len(original) == len(corrected) == len(years):
        return False
    for c in station.corrections:
        original = apply_correction(original, years, c.break_year, c.factor, mode)
    return all(
        a == b if a is None or b is None else math.isclose(a, b, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
        for a, b in zip(original.to_list(), corrected.to_list(), strict=True)
    )


def _resolve_break_dates(
    result: HomogenizationResult, break_dates: Mapping[str, Mapping[int, date]]
) -> dict[str, dict[int, date]]:
    """Return {station_id: {break_year: first day after the break}} for all corrections."""
    by_id = {str(sid): dates for sid, dates in break_dates.items()}
    if len(by_id) < len(break_dates):
        msg = "`break_dates` names a station twice, as a number and as a string."
        raise ValueError(msg)
    unknown = [sid for sid in by_id if sid not in result.station_results]
    if unknown:
        msg = f"`break_dates` names station(s) that are not in the result: {unknown[:_SAMPLE_SIZE]}"
        raise ValueError(msg)
    return {sid: _station_dates(station, sid, by_id.get(sid, {})) for sid, station in result.station_results.items()}


def _check_year(sid: str, year: float) -> int:
    """Return the break year as an int; manual overrides may hold it as a float."""
    if isinstance(year, Real) and not isinstance(year, bool) and MINYEAR <= year <= MAXYEAR and year == int(year):
        return int(year)
    msg = f"The break year {year!r} of station {sid!r} is not a year."
    raise ValueError(msg)


def _station_dates(station: StationResult, sid: str, given: Mapping[int, date]) -> dict[int, date]:
    years = sorted({_check_year(sid, c.break_year) for c in station.corrections})
    days = {year: date(year, 1, 1) for year in years}
    for year, day in given.items():
        if year not in days:
            msg = (
                f"`break_dates`: station {sid!r} has no correction with break year {year!r}; its break years: {years}."
            )
            raise ValueError(msg)
        if not isinstance(day, date):
            msg = f"`break_dates` must hold datetime.date values, got {day!r} for station {sid!r}."
            raise TypeError(msg)
        if abs(day.year - year) > 1:
            msg = (
                f"`break_dates`: {day} is not plausible for break year {year} of station {sid!r}; it must lie "
                f"between {year - 1}-01-01 and {year + 1}-12-31."
            )
            raise ValueError(msg)
        days[year] = day.date() if isinstance(day, datetime) else day
    if any(days[a] >= days[b] for a, b in pairwise(years)):
        ordered = {year: str(days[year]) for year in years}
        msg = f"`break_dates` puts the breaks of station {sid!r} out of order: {ordered}."
        raise ValueError(msg)
    return days


def _check_factor(sid: str, factor: float, mode: CorrectionMode) -> float:
    """Reject factors that would destroy the data; only manual overrides can hold them."""
    if not math.isfinite(factor) or (mode == "ratio" and factor < 0):
        kind = "a finite, non-negative ratio" if mode == "ratio" else "a finite offset"
        msg = f"The correction {factor!r} of station {sid!r} is not {kind}."
        raise ValueError(msg)
    return float(factor)


def _warn_unknown_stations(station_ids: pl.Series, result: HomogenizationResult) -> None:
    known = pl.Series(list(result.station_results), dtype=pl.String)
    unknown = station_ids.filter(~station_ids.is_in(known.implode())).unique().sort()
    if len(unknown):
        warnings.warn(
            f"apply_to: {len(unknown)} station(s) in `values` are not in the result and are returned unchanged, "
            f"e.g. {unknown.head(_SAMPLE_SIZE).to_list()}.",
            stacklevel=4,
        )
