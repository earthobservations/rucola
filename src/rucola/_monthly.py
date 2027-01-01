"""Monthly factors for the annual corrections (not part of the paper, González-Rouco et al. 2001).

The breaks and the annual factors stay as they are; only the seasonal cycle of
each correction is estimated, in four steps:

1. Every calendar month of a station is compared with the reference stations of
   its correction, which are corrected with their constant annual factors.
2. A yearly cycle (two harmonics) is fitted to the monthly steps at each break,
   weighted by their noise.
3. The cycle is shrunk toward zero the noisier it is, the second harmonic more.
4. It is rescaled, so that the annual correction stays the same.

For daily data, :func:`daily_nodes` interpolates between the months such that
the monthly means of the correction are kept, following Sheng & Zwiers (1998).

Everything here works per segment: the years between two breaks, with the sum
(difference mode) or product (ratio mode) of all corrections from there on.
"""

from __future__ import annotations

import calendar
import math
import warnings
from bisect import bisect_right
from dataclasses import replace
from functools import lru_cache
from statistics import median, stdev
from typing import TYPE_CHECKING, get_args

import polars as pl

from rucola._algorithms import (
    CorrectionMode,
    _solve,
    apply_correction,
    build_reference_series,
    compute_q_series,
)
from rucola._preprocessing import _check_columns, _clean_dates, _clean_values, _detect_resolution
from rucola._results import _reference_stations

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rucola._algorithms import NeighborInfo
    from rucola._results import CorrectionRecord, HomogenizationResult, StationResult

_MONTHS = 12
_SAMPLE_SIZE = 5
_NEAR_ZERO = 1e-9
_MIN_VALUES = 3  # values of a calendar month in a segment, and after the last break
_MIN_MONTHS = 8  # calendar months with an estimate, or the correction stays constant
_MAX_LOG = 1.1  # a monthly step, and the seasonal deviation, are at most a factor of 3
# Q values further from the median of their segment than this many scaled MADs are moved to there
_OUTLIER_SCALES = 3.5
_MAD_TO_SD = 1.4826  # for normally distributed values
_MAX_ZERO_SHARE = 1 / 3  # ratio mode: a calendar month with more zeros than this is not limited
# How strongly each harmonic is shrunk, in multiples of its noise (chosen in the study)
_SHRINK_FIRST, _SHRINK_SECOND = 2.0, 4.0

# The data of one station: {(year, month): value}
Months = dict[tuple[int, int], float]


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def _read_monthly(result: HomogenizationResult, values: pl.DataFrame) -> dict[str, Months]:
    """Return {station_id: {(year, month): value}} of the monthly input."""
    if isinstance(values, pl.LazyFrame):
        msg = "`monthly_values` is a LazyFrame; estimate_monthly needs a DataFrame. Call .collect() first."
        raise TypeError(msg)
    _check_columns(values, frozenset({"station_id", "date", "value"}), "monthly_values")
    if "parameter" in values.columns:
        parameters = values["parameter"].drop_nulls().unique().sort().to_list()
        if len(parameters) > 1:
            msg = f"`monthly_values` contains multiple parameters: {parameters!r}. Filter to the result's one first."
            raise ValueError(msg)
        if result.parameter != "unspecified" and parameters and str(parameters[0]) != result.parameter:
            warnings.warn(
                f"estimate_monthly: the result is for parameter {result.parameter!r}, but `monthly_values` holds "
                f"{str(parameters[0])!r}. If it is the same parameter under another name, pass "
                "monthly_values.drop('parameter') to avoid this warning.",
                stacklevel=4,
            )
    years_only = values["date"].dtype.is_integer()
    cleaned = _clean_dates(_clean_values(values))
    frame = cleaned.select(
        pl.col("station_id").cast(pl.String),
        pl.col("date").dt.date().alias("_day"),
        pl.col("date").dt.year().alias("_year"),
        pl.col("date").dt.month().alias("_month"),
        pl.col("value").cast(pl.Float64),
    ).filter(pl.col("station_id").is_in(list(result.station_results)))
    detected = _detect_resolution(frame, ["station_id"], years_only=years_only)
    wrong = detected.filter(
        (pl.col("_resolution") == "annual") | ((pl.col("_resolution") == "daily") & ~pl.col("_assumed"))
    )
    if not wrong.is_empty() or frame.select("station_id", "_year", "_month").is_duplicated().any():
        ids = wrong["station_id"].sort().head(_SAMPLE_SIZE).to_list()
        msg = (
            "`monthly_values` must be monthly data, with one record per station and month"
            f"{f'; station_id(s) {ids} look daily or annual' if ids else ''}. Aggregate daily data with "
            "compute_monthly_totals or compute_monthly_means."
        )
        raise ValueError(msg)
    data: dict[str, Months] = {}
    for sid, _, year, month, value in frame.filter(pl.col("value").is_not_null()).iter_rows():
        data.setdefault(sid, {})[year, month] = value
    return data


def _annual_from_months(station: StationResult, months: Months, mode: CorrectionMode) -> list[float | None]:
    """Aggregate the complete years as the annual series: means, or totals if those fit it better.

    Totals are only considered in ratio mode: in difference mode the monthly
    offsets have the unit of the annual series, so it must hold means.
    """
    means: list[float | None] = []
    for year in station.years.to_list():
        values = [months[year, m] for m in range(1, _MONTHS + 1) if (year, m) in months]
        means.append(None if len(values) < _MONTHS else sum(values) / _MONTHS)
    if mode == "difference":
        return means
    # Totals and means differ by a factor of 12, so at most one of them can come close
    ratios = [m / o for m, o in zip(means, station.annual_original.to_list(), strict=True) if m and o and m / o > 0]
    if ratios and abs(math.log(median(ratios) * _MONTHS)) < abs(math.log(median(ratios))):
        return [None if m is None else m * _MONTHS for m in means]
    return means


def _check_against_annual(sid: str, station: StationResult, months: Months, mode: CorrectionMode) -> None:
    """Raise if `months` cannot be the uncorrected data behind the annual series of the station."""
    rows = [
        (a, o, c)
        for a, o, c in zip(
            _annual_from_months(station, months, mode),
            station.annual_original.to_list(),
            station.annual_corrected.to_list(),
            strict=True,
        )
        if a is not None and o is not None and c is not None and (mode == "difference" or min(a, o, c) > 0)
    ]
    if len(rows) < _MIN_VALUES:  # too few complete years to tell
        return

    def gap(x: float, y: float) -> float:
        return math.log(x / y) if mode == "ratio" else x - y

    # Already corrected: where the annual correction applies, the data follow the corrected series.
    # Relative to the other years, as winsorizing or weighting by days can shift all years a little.
    smallest = 0.02 if mode == "ratio" else 0.1
    changed = [(a, o, c) for a, o, c in rows if abs(gap(c, o)) > smallest]
    unchanged = [gap(a, o) for a, o, c in rows if abs(gap(c, o)) <= _NEAR_ZERO]
    if len(changed) >= _MIN_VALUES and len(unchanged) >= _MIN_VALUES:
        base = median(unchanged)
        if median((gap(a, o) - base) / gap(c, o) for a, o, c in changed) > 0.5:  # noqa: PLR2004
            msg = (
                f"`monthly_values` of station {sid!r} look already corrected: they follow the corrected annual "
                "series, not the original one. Pass the uncorrected data."
            )
            raise ValueError(msg)

    originals = [o for _, o, _ in rows]
    if mode == "ratio":
        wrong = not 0.8 <= median(a / o for a, o, _ in rows) <= 1.25  # noqa: PLR2004
    else:
        spread = stdev(originals)
        limit = max(2 * spread, 0.01 * abs(median(originals)), 0.1)
        wrong = abs(median(a - o for a, o, _ in rows)) > limit
    if wrong:
        aggregate = "totals or means" if mode == "ratio" else "means"
        msg = (
            f"`monthly_values` of station {sid!r} do not fit the annual series of the result: their yearly "
            f"{aggregate} differ from it. Check the unit, the parameter and whether the months are totals or means."
        )
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


def _limit_outliers(q: list[float | None], segment: list[int], mode: CorrectionMode) -> list[float | None]:
    """Return the Q-series of one calendar month with single extreme values of the station moved inwards.

    An extreme season that the reference stations share cancels in the
    Q-series; one of the station alone would otherwise pass for a seasonal cycle
    of the break, above all in a short segment. Values are limited to the median
    of their segment plus or minus a multiple of the scatter (MAD), which is
    pooled over the segments of the month. Ratios are compared as square roots,
    as they are skewed and can be zero. A calendar month with many zeros is left
    as it is: the scatter around a median among them says little about the upper
    tail, and cutting it there biases the factors.
    """
    if mode == "ratio":
        values = [v for v in q if v is not None]
        if sum(v <= _NEAR_ZERO for v in values) > _MAX_ZERO_SHARE * len(values):
            return q
    scaled = [None if v is None else math.sqrt(max(v, 0.0)) if mode == "ratio" else v for v in q]
    segments: dict[int, list[float]] = {}
    for x, s in zip(scaled, segment, strict=True):
        if x is not None:
            segments.setdefault(s, []).append(x)
    centres = {s: median(values) for s, values in segments.items()}
    deviations = [abs(x - centres[s]) for s, values in segments.items() for x in values]
    limit = _OUTLIER_SCALES * _MAD_TO_SD * median(deviations) if deviations else 0.0
    if not limit > 0:  # most values alike, as in dry months: nothing tells what is extreme
        return q
    limited = list(q)
    for i, (x, s) in enumerate(zip(scaled, segment, strict=True)):
        if x is not None and abs(x - centres[s]) > limit:
            y = centres[s] + math.copysign(limit, x - centres[s])
            limited[i] = max(y, 0.0) ** 2 if mode == "ratio" else y
    return limited


def _monthly_steps(
    q: list[float | None], segment: list[int], n_segments: int, mode: CorrectionMode
) -> list[tuple[float, float] | None]:
    """Return (step, noise variance) from each segment to segment `n_segments - 1`, of one calendar month.

    The step is an offset (difference mode) or a log factor (ratio mode) and
    includes all breaks in between; None if the month has too few values. Later
    segments are not used.
    """
    used = [v if s < n_segments else None for v, s in zip(q, segment, strict=True)]
    values: list[list[float]] = [[] for _ in range(n_segments)]
    for v, s in zip(_limit_outliers(used, segment, mode), segment, strict=True):
        if v is not None:
            values[s].append(v)
    means = [sum(v) / len(v) if v else 0.0 for v in values]
    degrees = sum(len(v) - 1 for v in values if v)
    squares = sum((x - mean) ** 2 for v, mean in zip(values, means, strict=True) for x in v)
    variance = squares / degrees if degrees > 0 else 0.0

    last, n_last = means[-1], len(values[-1])
    steps: list[tuple[float, float] | None] = []
    for v, mean in zip(values[:-1], means[:-1], strict=True):
        n = len(v)
        if min(n, n_last) < _MIN_VALUES or (mode == "ratio" and min(mean, last) <= _NEAR_ZERO):
            steps.append(None)
        elif mode == "difference":
            steps.append((last - mean, variance * (1 / n + 1 / n_last)))
        else:
            step = max(-_MAX_LOG, min(_MAX_LOG, math.log(last / mean)))
            steps.append((step, variance * (1 / (n * mean**2) + 1 / (n_last * last**2))))
    return steps


def _harmonic_fit(values: list[float], variances: list[float | None], harmonics: int) -> tuple[list[float], float]:
    """Fit a yearly cycle by least squares, weighted by 1 / variance; months without a variance have no weight.

    Returns the 12 values of the fitted cycle without its mean, and the sum of
    their noise variances.
    """
    positive = sorted(v for v in variances if v)
    # No month counts for much more than the others; without any noise all count alike
    floor = positive[len(positive) // 2] / 4 if positive else 1.0
    weights = [0.0 if v is None else floor / max(v, floor) for v in variances]
    design = [
        [1.0] + [f(2 * math.pi * k * m / _MONTHS) for k in range(1, harmonics + 1) for f in (math.cos, math.sin)]
        for m in range(_MONTHS)
    ]
    size = 1 + 2 * harmonics
    normal = [
        [sum(weights[m] * design[m][a] * design[m][b] for m in range(_MONTHS)) for b in range(size)]
        for a in range(size)
    ]
    # Coefficients per unit of each monthly value
    columns = [_solve(normal, [weights[m] * design[m][a] for a in range(size)]) for m in range(_MONTHS)]
    # Never singular: at least _MIN_MONTHS months have a weight
    solved = [c for c in columns if c is not None]
    hat = [[sum(design[i][a] * solved[j][a] for a in range(size)) for j in range(_MONTHS)] for i in range(_MONTHS)]
    level = [sum(hat[i][j] for i in range(_MONTHS)) / _MONTHS for j in range(_MONTHS)]
    hat = [[hat[i][j] - level[j] for j in range(_MONTHS)] for i in range(_MONTHS)]
    curve = [sum(hat[i][j] * values[j] for j in range(_MONTHS)) for i in range(_MONTHS)]
    noise = sum(hat[i][j] ** 2 * (variances[j] or 0.0) for i in range(_MONTHS) for j in range(_MONTHS))
    return curve, noise


def _shrinkage(curve: list[float], noise: float, strength: float) -> float:
    """Return the share of a fitted cycle to keep, by how large it is compared with its noise."""
    energy = sum(x * x for x in curve)
    return max(0.0, 1 - strength * noise / energy) if energy > 0 else 0.0


def _seasonal_deviation(steps: list[tuple[float, float] | None]) -> list[float]:
    """Return the deviation of each month from the annual correction: smoothed and shrunk."""
    known = [s for s in steps if s is not None]
    level = sum(step for step, _ in known) / len(known)
    values = [0.0 if s is None else s[0] - level for s in steps]
    centre = sum(values) / _MONTHS
    values = [v - centre for v in values]
    variances = [None if s is None else s[1] for s in steps]
    first = _harmonic_fit(values, variances, 1)
    both = _harmonic_fit(values, variances, 2)
    second = [b - a for a, b in zip(first[0], both[0], strict=True)]
    keep_first = _shrinkage(first[0], first[1], _SHRINK_FIRST)
    keep_second = _shrinkage(second, max(both[1] - first[1], 0.0), _SHRINK_SECOND)
    return [keep_first * a + keep_second * b for a, b in zip(first[0], second, strict=True)]


def _rescale(deviation: list[float], annual: float, climate: list[float], mode: CorrectionMode) -> list[float]:
    """Return the 12 offsets or factors with this deviation whose annual effect is `annual`.

    `annual` is the offset (difference) or the log factor (ratio) of the
    segment, `climate` the mean of each month in it.
    """
    if mode == "difference":
        return [annual + d for d in deviation]
    factors = [math.exp(max(-_MAX_LOG, min(_MAX_LOG, d))) for d in deviation]
    total = sum(p * f for p, f in zip(climate, factors, strict=True))
    scale = math.exp(annual) * sum(climate) / total if total > 0 else math.exp(annual)
    return [f * scale for f in factors]


def _compared_segment(series_by_month: list[list[float | None]], segment: list[int], n_breaks: int) -> int:
    """Return the segment that the earlier ones are compared with: the latest with enough data.

    Usually that is the one after the last break. If it is too short, the
    corrections before an earlier break still get their cycle, from the segment
    that has enough data behind them; those of later breaks stay constant. 0 if
    there is none.
    """
    for compared in range(n_breaks, 0, -1):
        enough = sum(
            sum(v is not None and s == compared for v, s in zip(q, segment, strict=True)) >= _MIN_VALUES
            for q in series_by_month
        )
        if enough >= _MIN_MONTHS:
            return compared
    return 0


def _segment_factors(
    station: StationResult,
    months: Months,
    references: list[tuple[NeighborInfo, list[CorrectionRecord], Months]],
    mode: CorrectionMode,
    corrections: list[CorrectionRecord],
) -> list[list[float] | None]:
    """Return the 12 factors or offsets of every earlier segment, None if it has too little data."""
    years = station.years.to_list()
    year_series = pl.Series("year", years)
    breaks = [c.break_year for c in corrections]
    segment = [bisect_right(breaks, y) for y in years]
    neighbors = [info for info, _, _ in references]

    series_by_month = []
    for month in range(1, _MONTHS + 1):
        columns = {}
        for info, records, data in references:
            series = pl.Series(info.station_id, [data.get((y, month)) for y in years], dtype=pl.Float64)
            for c in records:
                series = apply_correction(series, year_series, c.break_year, c.factor, mode)
            columns[info.station_id] = series
        candidate = pl.Series("candidate", [months.get((y, month)) for y in years], dtype=pl.Float64)
        reference = build_reference_series(pl.DataFrame(columns), neighbors, mode)
        series_by_month.append(compute_q_series(candidate, reference, mode).to_list())

    compared = _compared_segment(series_by_month, segment, len(corrections))
    by_month = [_monthly_steps(q, segment, compared + 1, mode) for q in series_by_month]

    factors: list[list[float] | None] = []
    for j in range(len(corrections)):
        if j >= compared:  # no data to compare with behind this break
            factors.append(None)
            continue
        steps = [m[j] for m in by_month]
        if sum(s is not None for s in steps) < _MIN_MONTHS:
            factors.append(None)
            continue
        later = [c.factor for c in corrections[j:]]
        annual = sum(later) if mode == "difference" else sum(math.log(f) for f in later)
        climate = []
        for month in range(1, _MONTHS + 1):
            own = [months[y, month] for y, s in zip(years, segment, strict=True) if s == j and (y, month) in months]
            climate.append(sum(own) / len(own) if own else 0.0)
        factors.append(_rescale(_seasonal_deviation(steps), annual, climate, mode))
    return factors


def _per_correction(
    segments: list[list[float] | None], corrections: list[CorrectionRecord], mode: CorrectionMode
) -> list[list[float] | None]:
    """Turn the factors of the segments into those of each correction, which add up (multiply) to them."""
    result: list[list[float] | None] = [None] * len(corrections)
    later = [0.0 if mode == "difference" else 1.0] * _MONTHS
    for j in reversed(range(len(corrections))):
        factors = segments[j]
        if factors is None:  # this correction stays constant
            f = corrections[j].factor
            later = [x + f if mode == "difference" else x * f for x in later]
            continue
        result[j] = [a - b if mode == "difference" else a / b for a, b in zip(factors, later, strict=True)]
        later = factors
    return result


def _estimate_station(
    result: HomogenizationResult,
    station: StationResult,
    corrections: list[CorrectionRecord],
    data: dict[str, Months],
    mode: CorrectionMode,
) -> tuple[list[list[float] | None], str, bool]:
    """Return the monthly factors of each correction, why some are None and whether references are missing."""
    none: list[list[float] | None] = [None] * len(corrections)
    neighbors = _reference_stations(station)
    usable = [
        (n, result.station_results[n.station_id].corrections, data[n.station_id])
        for n in neighbors
        if n.station_id in result.station_results and n.station_id in data
    ]
    if station.station_id not in data:
        return none, "no monthly data of the station", False
    if not neighbors:
        return none, "no reference stations recorded", False
    if not usable:
        return none, "no reference station both in the result and in the data", False
    if len({c.break_year for c in corrections}) < len(corrections):
        return none, "two corrections in one year", False
    if mode == "ratio" and any(not c.factor > 0 for c in corrections):
        return none, "a factor that is not positive", False
    segments = _segment_factors(station, data[station.station_id], usable, mode, corrections)
    monthly = _per_correction(segments, corrections, mode)
    short = len(usable) < len(neighbors) and any(m is not None for m in monthly)
    return monthly, "too few monthly values around the break", short


def estimate_monthly(result: HomogenizationResult, monthly_values: pl.DataFrame) -> HomogenizationResult:
    """Return `result` with monthly factors; see :meth:`~rucola.HomogenizationResult.estimate_monthly`."""
    mode = result.mode
    if mode not in get_args(CorrectionMode):
        msg = (
            "This result does not record its correction mode (for example because an earlier rucola version saved "
            "it). Set result.mode to 'ratio' or 'difference', whichever run() used, and call estimate_monthly again."
        )
        raise ValueError(msg)
    data = _read_monthly(result, monthly_values)
    for sid, station in result.station_results.items():
        if sid in data:
            _check_against_annual(sid, station, data[sid], mode)

    constant: dict[str, list[str]] = {}  # reason -> corrections that stay constant
    fewer: list[str] = []  # stations estimated without some of their reference stations
    station_results = {}
    total = 0
    for sid, station in result.station_results.items():
        corrections = sorted(
            (replace(c, monthly_factors=None) for c in station.corrections), key=lambda c: c.break_year
        )
        total += len(corrections)
        station_results[sid] = replace(station, corrections=corrections)
        if not corrections:
            continue
        monthly, reason, short = _estimate_station(result, station, corrections, data, mode)
        for c, factors in zip(corrections, monthly, strict=True):
            c.monthly_factors = factors
            if factors is None:
                constant.setdefault(reason, []).append(f"{sid} {c.break_year}")
        if short:
            fewer.append(sid)

    _warn(constant, fewer, total)
    return replace(result, station_results=station_results)


def _warn(constant: dict[str, list[str]], fewer: list[str], total: int) -> None:
    """Report everything that was not estimated as run() saw the network, in one warning."""
    parts = []
    if constant:
        n = sum(map(len, constant.values()))
        reasons = "; ".join(
            f"{reason}: {len(found)}, e.g. {found[:_SAMPLE_SIZE]}" for reason, found in constant.items()
        )
        parts.append(f"{n} of {total} correction(s) keep their constant factor ({reasons}).")
    if fewer:
        parts.append(
            f"{len(fewer)} station(s) were estimated without some of their reference stations, which are not in the "
            f"result (RunConfig.station_ids) or in the data, e.g. {fewer[:_SAMPLE_SIZE]}."
        )
    if parts:
        warnings.warn(f"estimate_monthly: {' '.join(parts)}", stacklevel=4)


# ---------------------------------------------------------------------------
# Daily interpolation
# ---------------------------------------------------------------------------


def month_length(index: int) -> int:
    """Return the days of month `index`, counted as year * 12 + month - 1."""
    year, month = divmod(index, _MONTHS)
    return calendar.monthrange(year, month + 1)[1]


@lru_cache(maxsize=8)
def _tridiagonal(first: int, last: int) -> tuple[list[float], list[float], list[float]]:
    """Return the eliminated system of :func:`daily_nodes`, which does not depend on the targets."""
    lengths = [month_length(i) for i in range(first, last + 1)]
    lower, diagonal, upper = [], [], []
    for position, length in enumerate(lengths):
        before = lengths[position - 1] if position else length
        after = lengths[position + 1] if position + 1 < len(lengths) else length
        mid = (length - 1) / 2
        # Share of the neighboring nodes in the mean of this month
        a = sum(mid - d for d in range(length) if d < mid) / (length * (length + before) / 2)
        c = sum(d - mid for d in range(length) if d > mid) / (length * (length + after) / 2)
        lower.append(a)
        diagonal.append(1 - a - c)
        upper.append(c)
    # The ends have no neighbor: their share stays with the node itself
    diagonal[0] += lower[0]
    diagonal[-1] += upper[-1]
    factors = [0.0] * len(lengths)
    for i in range(1, len(lengths)):
        factors[i] = lower[i] / diagonal[i - 1]
        diagonal[i] -= factors[i] * upper[i - 1]
    return factors, diagonal, upper


def daily_nodes(targets: Sequence[float], first: int, last: int) -> dict[int, float]:
    """Return a value at the middle of each month from `first` to `last` (year * 12 + month - 1).

    Linear interpolation between these values has, in every calendar month, the
    mean `targets[month]`, leap years and year ends included. The system is
    tridiagonal and strongly diagonally dominant, so that two extra years at
    each end leave no trace of where it was cut off.
    """
    start, end = max(first - 24, _MONTHS), min(last + 24, 10_000 * _MONTHS - 1)
    factors, diagonal, upper = _tridiagonal(start, end)
    right = [targets[index % _MONTHS] for index in range(start, end + 1)]
    for i in range(1, len(right)):
        right[i] -= factors[i] * right[i - 1]
    nodes = [0.0] * len(right)
    nodes[-1] = right[-1] / diagonal[-1]
    for i in reversed(range(len(right) - 1)):
        nodes[i] = (right[i] - upper[i] * nodes[i + 1]) / diagonal[i]
    return dict(zip(range(start, end + 1), nodes, strict=True))
