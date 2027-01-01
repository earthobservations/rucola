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
from rucola._monthly import daily_nodes, month_length
from rucola._preprocessing import Resolution, _check_columns, _clean_dates, _clean_values, _detect_resolution

if TYPE_CHECKING:
    from collections.abc import Mapping

    from rucola._results import HomogenizationResult, StationResult

_SAMPLE_SIZE = 5
_MONTHS = 12
_MONTHLY, _DAILY = 1, 2  # how a row gets its term
_TOLERANCE = 1e-6  # rounding alone differs by far less


def apply_corrections(
    result: HomogenizationResult,
    values: pl.DataFrame,
    break_dates: Mapping[str, Mapping[int, date]] | None,
    mode: CorrectionMode | None,
    resolution: Resolution | None = None,
) -> pl.DataFrame:
    """Return `values` corrected; see :meth:`~rucola.HomogenizationResult.apply_to`."""
    if isinstance(values, pl.LazyFrame):
        msg = "`values` is a LazyFrame; apply_to needs a DataFrame. Call .collect() first."
        raise TypeError(msg)
    if resolution not in (None, *get_args(Resolution)):
        msg = f"resolution must be 'daily', 'monthly', 'annual' or None, got {resolution!r}."
        raise ValueError(msg)
    passed, mode = mode, _resolve_mode(result, mode)
    _check_columns(values, frozenset({"station_id", "date", "value"}), "values")
    _check_parameter(result, values)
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

    seasonal = [sid for sid in rows if any(c.monthly_factors for c in result.station_results[sid].corrections)]
    joined = frame.join(pl.DataFrame(columns), on="_sid", how="left", maintain_order="left")
    if seasonal:
        segments = {sid: _segments(result.station_results[sid], days[sid], mode) for sid in seasonal}
        years_only = values["date"].dtype.is_integer()
        term = _seasonal_terms(joined, segments, resolution, years_only=years_only, mode=mode)
        joined = joined.with_columns(term)
        value = _with_seasonal(value, mode)

    dtype = values["value"].dtype
    return values.with_columns(
        joined.select(value.cast(dtype if dtype.is_float() else pl.Float64).alias("value")).to_series()
    )


def _with_seasonal(value: pl.Expr, mode: CorrectionMode) -> pl.Expr:
    """Use the monthly term of a row where there is one; it stands for all corrections of the row."""
    raw, term = pl.col("value"), pl.col("_seasonal")
    return pl.when(term.is_not_null()).then(raw * term if mode == "ratio" else raw + term).otherwise(value)


def _segments(station: StationResult, days: dict[int, date], mode: CorrectionMode) -> list[tuple[date, list[float]]]:
    """Return (end, 12 factors or offsets) of every segment before a break, the earliest first.

    The factors of a segment hold all corrections from its end on, so that the
    daily interpolation keeps their monthly means also with several breaks.
    """
    neutral = 1.0 if mode == "ratio" else 0.0
    later = [neutral] * _MONTHS
    segments = []
    for c in sorted(station.corrections, key=lambda c: days[c.break_year], reverse=True):
        factors = c.monthly_factors or [c.factor] * _MONTHS
        if len(factors) != _MONTHS:
            msg = f"The monthly_factors of station {station.station_id!r} are not 12 values."
            raise ValueError(msg)
        factors = [_check_factor(station.station_id, f, mode) for f in factors]
        later = [a * b if mode == "ratio" else a + b for a, b in zip(later, factors, strict=True)]
        segments.append((days[c.break_year], later))
    return segments[::-1]


def _seasonal_terms(
    joined: pl.DataFrame,
    steps: dict[str, list[tuple[date, list[float]]]],
    resolution: Resolution | None,
    *,
    years_only: bool,
    mode: CorrectionMode,
) -> pl.Series:
    """Return the factor or offset of each row that gets a monthly one, null elsewhere.

    ``joined`` has the columns ``_sid``, ``_day``, ``value`` and ``_until_i``, the
    end of the i-th segment of the station. Rows of annual series, of other
    stations and after the last break are null.

    Each row is described by integers, and its term is gathered from small
    tables, which is far cheaper than joining or grouping the rows.
    """
    stations = list(steps)
    depth = max(map(len, steps.values()))
    ends = [c for c in joined.columns if c.startswith("_until_")]
    behind = pl.sum_horizontal((pl.col("_day") >= pl.col(c)).fill_null(value=False).cast(pl.Int64) for c in ends)
    code = pl.col("_sid").replace_strict(stations, range(len(stations)), default=None, return_dtype=pl.Int64)
    breaks = pl.lit(pl.Series([len(steps[sid]) for sid in stations], dtype=pl.Int64)).gather(code)
    # Station and segment of the row in one number, null if no monthly factor can apply to it
    keys = joined.select(pl.when(behind < breaks).then(code * depth + behind).alias("_key")).to_series()

    affected = pl.Series(stations, dtype=pl.String).gather((keys.drop_nulls() // depth).unique())
    if resolution is None:
        dated = joined.select(
            "_sid", "_day", pl.col("_day").dt.year().alias("_year"), pl.col("_day").dt.month().alias("_month")
        )
        resolutions = _resolutions(dated, affected, years_only=years_only)
    else:
        resolutions = pl.DataFrame({"_sid": affected}).with_columns(_resolution=pl.lit(resolution))
    _check_one_per_period(joined, resolutions)
    found = dict(resolutions.iter_rows())
    codes = {"monthly": _MONTHLY, "daily": _DAILY}
    kinds = pl.Series([codes.get(found.get(sid, "")) for sid in stations], dtype=pl.Int8)

    rows = joined.select("_day").with_columns(keys, kinds.gather(keys // depth).alias("_kind"))
    monthly = pl.Series(
        [
            steps[sid][i][1][m] if i < len(steps[sid]) else None
            for sid in stations
            for i in range(depth)
            for m in range(_MONTHS)
        ],
        dtype=pl.Float64,
    )
    position = pl.col("_key") * _MONTHS + pl.col("_day").dt.month() - 1
    is_monthly = pl.col("_kind") == _MONTHLY
    term = pl.when(is_monthly).then(pl.lit(monthly).gather(pl.when(is_monthly).then(position)))
    term = term.otherwise(_daily_terms(rows, stations, steps, mode))
    return rows.select(term.alias("_seasonal")).to_series()


def _resolutions(frame: pl.DataFrame, station_ids: pl.Series, *, years_only: bool) -> pl.DataFrame:
    """Return the detected resolution of these stations, or raise where the dates do not settle it."""
    detected = _detect_resolution(frame.rename({"_sid": "station_id"}), ["station_id"], years_only=years_only)
    detected = detected.rename({"station_id": "_sid"}).filter(pl.col("_sid").is_in(station_ids.implode()))
    # One value a year is annual data only if dated like it; else it may be one calendar month of monthly data
    day = pl.col("_day").dt.ordinal_day()
    next_day = pl.col("_day").dt.offset_by("1d").dt.ordinal_day()
    unstamped = frame.group_by("_sid").agg(((day != 1).any() & (next_day != 1).any()).alias("_unstamped"))
    detected = detected.join(unstamped, on="_sid", how="left")
    in_doubt = (pl.col("_resolution") == "annual") & pl.col("_unstamped") & pl.lit(value=not years_only)
    unclear = detected.filter(pl.col("_assumed") | pl.col("_resolution").is_null() | in_doubt)["_sid"].sort()
    if len(unclear):
        msg = (
            f"Cannot tell whether `values` of station_id(s) {unclear.head(_SAMPLE_SIZE).to_list()} are daily, "
            "monthly or annual, which matters for the monthly factors. Pass resolution=."
        )
        raise ValueError(msg)
    return detected.select("_sid", "_resolution")


def _check_one_per_period(frame: pl.DataFrame, resolutions: pl.DataFrame) -> None:
    """Raise if a series taken as monthly or annual has several records in a month or year."""
    year, month = pl.col("_day").dt.year(), pl.col("_day").dt.month()
    for resolution, period, columns in (("monthly", "month", [year, month]), ("annual", "year", [year])):
        sids = resolutions.filter(pl.col("_resolution") == resolution)["_sid"]
        if sids.is_empty():
            continue
        periods = frame.filter(pl.col("_sid").is_in(sids.implode())).select(
            "_sid", *(c.alias(f"_{i}") for i, c in enumerate(columns))
        )
        if periods.is_duplicated().any():
            msg = f"`values` has several records per station and {period}, which contradicts its resolution."
            raise ValueError(msg)


def _daily_terms(
    rows: pl.DataFrame,
    stations: list[str],
    steps: dict[str, list[tuple[date, list[float]]]],
    mode: CorrectionMode,
) -> pl.Expr:
    """Return the terms of the daily rows, interpolated so that the monthly means are the monthly factors.

    ``rows`` has the columns ``_day``, ``_key`` (station and segment) and ``_kind``.
    """
    index = pl.col("_day").dt.year().cast(pl.Int64) * _MONTHS + pl.col("_day").dt.month() - 1
    daily = pl.col("_kind") == _DAILY
    first, last = rows.filter(daily).select(first=index.min(), last=index.max()).row(0)
    if first is None:
        return pl.lit(None, dtype=pl.Float64)
    span = last - first + 1
    depth = max(map(len, steps.values()))
    used = rows.filter(daily)["_key"].unique().sort()

    # One table row per station, segment and month of the data: the keys that occur, one after the other
    months = range(first, last + 1)
    lengths = [month_length(m) for m in range(first - 1, last + 2)]
    solved: dict[tuple[float, ...], dict[int, float]] = {}
    nodes: list[float] = []
    previous: list[float] = []
    following: list[float] = []
    targets: list[float] = []
    for key in used.to_list():
        station, segment = divmod(key, depth)
        monthly = tuple(steps[stations[station]][segment][1])
        if monthly not in solved:
            solved[monthly] = daily_nodes(monthly, first, last)
        found = solved[monthly]
        own = [found[m] for m in months]
        nodes += own
        previous += [found.get(first - 1, own[0]), *own[:-1]]
        following += [*own[1:], found.get(last + 1, own[-1])]
        targets += [monthly[m % _MONTHS] for m in months]

    repeated = len(used)
    table = pl.DataFrame(
        {
            "node": pl.Series(nodes, dtype=pl.Float64),
            "previous": pl.Series(previous, dtype=pl.Float64),
            "following": pl.Series(following, dtype=pl.Float64),
            "target": pl.Series(targets, dtype=pl.Float64),
            "length": pl.Series(lengths[1:-1] * repeated, dtype=pl.Int64),
            "length_before": pl.Series(lengths[:-2] * repeated, dtype=pl.Int64),
            "length_after": pl.Series(lengths[2:] * repeated, dtype=pl.Int64),
        }
    ).select(
        "node",
        "target",
        before=(pl.col("previous") - pl.col("node")) / ((pl.col("length") + pl.col("length_before")) / 2),
        after=(pl.col("following") - pl.col("node")) / ((pl.col("length") + pl.col("length_after")) / 2),
        mid=(pl.col("length") - 1) / 2,
    )
    # Sharp changes make the curve overshoot. A ratio keeps at least half of its monthly
    # value, by flattening the curve of that month around its mean.
    node, before, after, mid, target = (pl.col(c) for c in ("node", "before", "after", "mid", "target"))
    lowest = pl.min_horizontal(node, node + before * mid, node + after * mid)
    flatten = pl.when((pl.lit(mode) == "ratio") & (lowest < target / 2)).then(target / 2 / (target - lowest))
    table = table.with_columns(keep=flatten.otherwise(1.0))

    rank = pl.lit(used).search_sorted(pl.col("_key"))
    position = pl.when(daily).then(rank * span + index - first)
    node, before, after, mid, target, keep = (
        pl.lit(table[c]).gather(position) for c in ("node", "before", "after", "mid", "target", "keep")
    )
    day = pl.col("_day").dt.day() - 1 - mid
    curve = node + pl.when(day < 0).then(-before).otherwise(after) * day
    return target + keep * (curve - target)


def _check_parameter(result: HomogenizationResult, values: pl.DataFrame) -> None:
    """Raise if `values` hold several parameters; warn if theirs has another name than the result's."""
    if "parameter" not in values.columns:
        return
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
            stacklevel=4,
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
