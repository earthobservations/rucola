import math
import operator
from dataclasses import dataclass
from itertools import compress
from typing import Literal, get_args

import polars as pl

_NEAR_ZERO = 1e-12
# A series whose range is this small relative to its values is constant: rounding
# (of means or differences, also in single precision) is all that differs.
_CONSTANT_TOL = 1e-6

# All valid group labels produced by the 6-step procedure.
GroupLabel = Literal[
    "",
    "H1",
    "I1",
    "H2",
    "I2",
    "HC3",
    "IC3",
    "H4",
    "I4",
    "HC4",
    "IC4",
    "HC5",
    "IC5",
    "HCC6",
    "ICC6",
    "UNTESTABLE",  # the last test the procedure needed could not be run
    "INSUFFICIENT_DATA",  # series too short or gap too large
    "UNVERIFIED",  # normalize() only: overrides or a moved break, so never tested
]
_VALID_GROUPS: frozenset[str] = frozenset(get_args(GroupLabel))

CorrectionMode = Literal["ratio", "difference"]

CorrelationMethod = Literal["raw", "first_difference"]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return earth_radius_km * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@dataclass
class NeighborInfo:
    station_id: str
    distance_km: float | None  # None when distance filtering is disabled
    correlation: float
    weight: float  # = r²  (square of Pearson correlation, per paper)


def build_distance_cache(stations: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Precompute all pairwise haversine distances between stations.

    Call once per ``Rucola`` instance and reuse across all procedure steps.
    """
    rows = {r["station_id"]: r for r in stations.select("station_id", "latitude", "longitude").iter_rows(named=True)}
    cache: dict[str, dict[str, float]] = {sid: {} for sid in rows}
    ids = list(rows)
    for i, sid_a in enumerate(ids):
        ra = rows[sid_a]
        for sid_b in ids[i + 1 :]:
            rb = rows[sid_b]
            d = haversine_km(ra["latitude"], ra["longitude"], rb["latitude"], rb["longitude"])
            cache[sid_a][sid_b] = d
            cache[sid_b][sid_a] = d
    return cache


def _first_differences(annual_wide: pl.DataFrame) -> pl.DataFrame:
    """Return the year-to-year differences of every station column.

    A difference is only taken between consecutive calendar years: it is null if
    either year has no value, or if the previous year has no row at all.
    ``annual_wide`` must be sorted by ``year``.
    """
    consecutive = pl.col("year").diff() == 1
    return annual_wide.select(
        "year",
        *(pl.when(consecutive).then(pl.col(c).diff()).alias(c) for c in annual_wide.columns if c != "year"),
    )


def _years_with_value(values: list[float | None]) -> int:
    """Return an integer with one bit set for every row that has a value."""
    # One byte per row, 0 or 1, so that & and bit_count() work on whole records
    return int.from_bytes(bytes(v is not None for v in values))


def _possibly_constant(values: list[float | None], levels: list[float | None], min_years: int) -> bool:
    """Whether a series may be constant over ``min_years`` or more of its values.

    ``levels`` are the values the series was derived from, which set the size of
    the rounding errors. No such series is missed: its constant values lie within
    ``_CONSTANT_TOL`` times the largest level, so ``min_years`` neighbors in
    sorted order do.
    """
    ordered = sorted(v for v in values if v is not None and not math.isnan(v))
    step = max(min_years, 1) - 1
    if len(ordered) <= step:
        return False
    scale = max(abs(v) for v in levels if v is not None and not math.isnan(v))
    return min(map(operator.sub, ordered[step:], ordered)) <= _CONSTANT_TOL * scale


def _magnitudes(levels: list[float | None], method: CorrelationMethod) -> list[float]:
    """Return the size of the numbers behind each row, for ``_is_constant``."""
    magnitudes = [0.0 if v is None else abs(v) for v in levels]
    if method == "first_difference":  # a difference is as exact as the larger of its two values
        return [max(pair) for pair in zip(magnitudes, [0.0, *magnitudes[:-1]], strict=True)]
    return magnitudes


def _is_constant(values: list[float | None], magnitudes: list[float], years: int) -> bool:
    """Whether a series is constant, up to rounding, over ``years``.

    ``years`` is a bit set from ``_years_with_value``, of rows that all have a value.
    """
    rows = years.to_bytes(len(values))
    shared = list(compress(values, rows))
    return max(shared) - min(shared) <= _CONSTANT_TOL * max(compress(magnitudes, rows))


@dataclass(frozen=True)
class _Column:
    """What ``build_correlation_cache`` needs to know of one series besides its correlations."""

    present: int  # the years with a value, see _years_with_value
    constant: tuple[list[float | None], list[float]] | None  # input of _is_constant, if it may be constant


def _describe_columns(
    annual_wide: pl.DataFrame, min_overlap_years: int, method: CorrelationMethod
) -> dict[str, _Column]:
    """Return the ``_Column`` of every station; each depends on its own series only."""
    series = _first_differences(annual_wide) if method == "first_difference" else annual_wide
    columns: dict[str, _Column] = {}
    for sid in annual_wide.columns:
        if sid == "year":
            continue
        values = series[sid].to_list()
        levels = values if method == "raw" else annual_wide[sid].to_list()
        maybe = _possibly_constant(values, levels, min_overlap_years)
        columns[sid] = _Column(_years_with_value(values), (values, _magnitudes(levels, method)) if maybe else None)
    return columns


def build_correlation_cache(
    annual_wide: pl.DataFrame,
    min_overlap_years: int = 10,
    method: CorrelationMethod = "raw",
    for_ids: list[str] | None = None,
    columns: dict[str, _Column] | None = None,
) -> dict[str, dict[str, float]]:
    """Precompute all valid pairwise Pearson correlations from the wide annual DataFrame.

    Only pairs with at least ``min_overlap_years`` jointly non-null observations
    are included. With ``method="first_difference"`` the year-to-year differences
    are correlated instead of the values, and the overlap is counted in
    differences. A pair has no correlation if either series is constant, up to
    rounding, over the years (or differences) both have.
    Call once per step (the corrected series changes each step).
    With ``for_ids`` only the correlations of these stations are computed, each
    still with all other stations. ``columns`` is the result of
    ``_describe_columns`` for the same frame, to save the work in repeated calls.
    """
    station_cols = [c for c in annual_wide.columns if c != "year"]
    if not station_cols:
        return {}

    if columns is None:
        columns = _describe_columns(annual_wide, min_overlap_years, method)
    series = _first_differences(annual_wide) if method == "first_difference" else annual_wide
    sub = series.select(station_cols)
    cache: dict[str, dict[str, float]] = {sid: {} for sid in (station_cols if for_ids is None else for_ids)}

    for sid_a, found in cache.items():
        others = [s for s in station_cols if s != sid_a]
        if not others:
            continue

        # One expression covers all partners, as one expression per partner is slow to build.
        # They all keep the name of sid_a, so their results are collected into one list. sid_a
        # comes first, as pl.corr(a, b) and pl.corr(b, a) can differ in the last bits.
        row = sub.select(pl.concat_list(pl.corr(pl.col(sid_a), pl.col(others)))).item()
        for sid_b, v in zip(others, row, strict=True):
            pair = (columns[sid_a], columns[sid_b])
            shared = pair[0].present & pair[1].present
            if v is None or math.isnan(v) or shared.bit_count() < min_overlap_years:
                continue
            # pl.corr of a constant series is rounding noise, often exactly 1 or -1
            if any(c.constant is not None and _is_constant(*c.constant, shared) for c in pair):
                continue
            found[sid_b] = v

    return cache


def _add_for_coverage(
    ranked: list[NeighborInfo],
    first: int,
    annual_wide: pl.DataFrame,
    candidate_id: str,
    target: int,
) -> list[NeighborInfo]:
    """Return the ``first`` of the ranked neighbors and those needed to cover the candidate's years.

    Going on down the ranking, a station is added if it has a value in a year of
    the candidate in which fewer than ``target`` of the chosen ones have one.
    """
    own = _years_with_value(annual_wide[candidate_id].to_list())
    # covered[i]: the years in which at least i + 1 chosen neighbors have a value. With a target
    # above len(ranked) no year gets there, so more layers than that change nothing
    covered = [0] * min(target, len(ranked) + 1)
    chosen: list[NeighborInfo] = []
    for rank, neighbor in enumerate(ranked):
        needed = own & ~covered[-1]
        if rank >= first and not needed:
            break
        years = _years_with_value(annual_wide[neighbor.station_id].to_list())
        if rank >= first and not years & needed:
            continue
        chosen.append(neighbor)
        for i in range(len(covered) - 1, 0, -1):
            covered[i] |= covered[i - 1] & years
        covered[0] |= years
    return chosen


def select_neighbors(  # noqa: C901, PLR0912, PLR0913
    candidate_id: str,
    stations: pl.DataFrame,
    annual_wide: pl.DataFrame,
    max_neighbors: int = 10,
    min_correlation: float = 0.5,
    max_distance_km: float | None = None,
    min_overlap_years: int = 10,
    allowed_ids: set[str] | None = None,
    *,
    dist_cache: dict[str, dict[str, float]] | None = None,
    corr_cache: dict[str, dict[str, float]] | None = None,
    correlation_method: CorrelationMethod = "raw",
    min_neighbors: int = 1,
    target_neighbors_per_year: int = 0,
) -> list[NeighborInfo]:
    """Select reference neighbors for a candidate station.

    Computes Pearson correlation on overlapping non-null years and filters to
    min_correlation. Weights = r² (square of correlation). If max_distance_km is
    given, stations beyond that radius are excluded first. allowed_ids restricts
    the reference pool (used in steps 2–6 of the procedure). If fewer than
    min_neighbors stations qualify, none are returned.

    At most ``max_neighbors`` are returned, the best correlated first, unless
    ``target_neighbors_per_year`` is above 0. Then further stations follow, in the
    order of their correlation, each of which has a value in a year of the
    candidate (a row of ``annual_wide``) in which fewer than that many of the
    chosen stations have one.

    ``correlation_method`` selects what is correlated, see
    ``build_correlation_cache``. A ``corr_cache`` must have been built with the
    same method and ``min_overlap_years``.

    Pass ``dist_cache`` and ``corr_cache`` (from ``build_distance_cache`` /
    ``build_correlation_cache``) for a large speedup on repeated calls.
    """
    if candidate_id not in annual_wide.columns:
        return []

    neighbors: list[NeighborInfo] = []

    if corr_cache is not None:
        # Fast path: O(1) dict lookups instead of per-pair DataFrame ops
        cand_dists = dist_cache.get(candidate_id, {}) if dist_cache is not None else {}
        cand_corrs = corr_cache.get(candidate_id, {})
        candidates = [
            sid
            for sid in annual_wide.columns
            if sid not in {"year", candidate_id} and (allowed_ids is None or sid in allowed_ids)
        ]
        for sid in candidates:
            dist: float | None = cand_dists.get(sid)
            if max_distance_km is not None:
                if dist is None:
                    continue
                if dist > max_distance_km:
                    continue
            corr = cand_corrs.get(sid)
            if corr is None or corr < min_correlation:
                continue
            neighbors.append(NeighborInfo(sid, dist, corr, weight=corr**2))
    else:
        # Slow path: one pair at a time (fallback / no-cache case)
        rows = {r["station_id"]: r for r in stations.iter_rows(named=True)}
        cand = rows[candidate_id]
        # Column order, as in the fast path, so that ties are broken alike
        for sid in annual_wide.columns:
            if sid in {"year", candidate_id} or sid not in rows:
                continue
            row = rows[sid]
            if allowed_ids is not None and sid not in allowed_ids:
                continue
            dist = (
                haversine_km(cand["latitude"], cand["longitude"], row["latitude"], row["longitude"])
                if max_distance_km is not None
                else None
            )
            if max_distance_km is not None and dist is not None and dist > max_distance_km:
                continue
            pair = annual_wide.select("year", candidate_id, sid)
            found = build_correlation_cache(pair, min_overlap_years, correlation_method, [candidate_id])
            corr = found[candidate_id].get(sid)
            if corr is None or corr < min_correlation:
                continue
            neighbors.append(NeighborInfo(sid, dist, corr, weight=corr**2))

    if len(neighbors) < min_neighbors:
        return []
    neighbors.sort(key=lambda n: n.correlation, reverse=True)
    if target_neighbors_per_year > 0:
        return _add_for_coverage(neighbors, max_neighbors, annual_wide, candidate_id, target_neighbors_per_year)
    return neighbors[:max_neighbors]


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve a small dense linear system; None if it is singular."""
    n = len(rhs)
    rows = [[*row, value] for row, value in zip(matrix, rhs, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(rows[i][col]))
        if abs(rows[pivot][col]) < _NEAR_ZERO:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for i in range(n):
            if i != col:
                factor = rows[i][col] / rows[col][col]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[col], strict=True)]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def _linked_groups(columns: list[list[float | None]]) -> list[list[int]]:
    """Group the columns that are connected through years with values in common."""
    present = [{t for t, v in enumerate(col) if v is not None} for col in columns]
    groups: list[list[int]] = []
    for j in range(len(columns)):
        linked = [g for g in groups if any(present[j] & present[k] for k in g)]
        groups = [g for g in groups if g not in linked]
        groups.append([k for g in linked for k in g] + [j])
    return groups


def _align_to_common_period(
    columns: list[list[float | None]],
    weights: list[float],
    mode: CorrectionMode,
) -> list[list[float | None]]:
    """Remove the effect of different record lengths from neighbor anomalies.

    ``columns`` hold each neighbor relative to its own mean (difference or ratio).
    A mean over 1950–1980 and one over 1990–2020 are not comparable, so each
    column gets one further constant (an offset in difference mode, a factor in
    ratio mode), chosen such that over its own years every neighbor agrees on
    average with the weighted reference of all neighbors. This needs no period
    common to all of them, only that their records overlap in a chain. Columns
    covering the same years are returned unchanged.
    """
    masks = [[v is None for v in col] for col in columns]
    if all(mask == masks[0] for mask in masks):
        return columns

    n = len(columns)
    matrix = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    for row in zip(*columns, strict=True):
        values = {j: v for j, v in enumerate(row) if v is not None}
        if not values:
            continue
        total = sum(weights[j] for j in values)
        mean = sum(weights[j] * v for j, v in values.items()) / total
        # What each neighbor k adds to the equation of every neighbor present this year
        shares = [(k, weights[k] * (1.0 if mode == "difference" else other) / total) for k, other in values.items()]
        for j, v in values.items():
            # The linear equation for the constants, x_k being the unknowns:
            #   difference: sum_t (v_jt - x_j) = sum_t G_t,  G_t = sum_k w_k (v_kt - x_k) / W_t
            #   ratio:      sum_t x_j v_jt     = sum_t G_t,  G_t = sum_k w_k x_k v_kt / W_t
            matrix[j][j] += 1.0 if mode == "difference" else v
            equation = matrix[j]
            for k, share in shares:
                equation[k] -= share
            if mode == "difference":
                rhs[j] += v - mean

    # The equations fix the constants only relative to each other. In every linked
    # group, one equation is redundant and is replaced by: the weighted average of
    # the constants is neutral.
    neutral = 0.0 if mode == "difference" else 1.0
    for group in _linked_groups(columns):
        first = group[0]
        matrix[first] = [weights[k] if k in group else 0.0 for k in range(n)]
        rhs[first] = neutral * sum(weights[k] for k in group)

    constants = _solve(matrix, rhs)
    if constants is None or (mode == "ratio" and min(constants) <= 0.0):
        return columns
    return [
        [None if v is None else (v - x if mode == "difference" else v * x) for v in col]
        for col, x in zip(columns, constants, strict=True)
    ]


def build_reference_series(
    annual_wide: pl.DataFrame,
    neighbors: list[NeighborInfo],
    mode: CorrectionMode = "ratio",
) -> pl.Series:
    """Build the weighted reference series G_i.

    Each neighbor is first expressed relative to its own level, so that a
    neighbor's climatology does not shift the reference when its record starts,
    ends or has gaps. Where the neighbors cover different years, their levels are
    adjusted to be comparable (see ``_align_to_common_period``).

    ratio mode (precipitation, Eq. 3 González-Rouco 2001): neighbors are divided
    by their level, producing a dimensionless series.
    G_i = Σ_j( r_j² · Q_ij/Q̄_j ) / Σ_j( r_j² )

    difference mode (temperature): the level is subtracted, and the weighted
    mean level of all neighbors is added back.
    G_i = L + Σ_j( r_j² · (T_ij - T̄_j) ) / Σ_j( r_j² ),  L = Σ_j( r_j² · T̄_j ) / Σ_j( r_j² )

    If all neighbors cover the same years, this is the weighted mean of
    Q_ij/Q̄_j (ratio) or of T_ij (difference).
    """
    valid: list[tuple[NeighborInfo, list[float | None], float]] = []
    for n in neighbors:
        series = annual_wide[n.station_id].cast(pl.Float64)
        mean = series.mean()
        # A weight of 0 (correlation 0) contributes nothing, so it must not count
        if n.weight <= 0.0 or not isinstance(mean, float) or (mode == "ratio" and mean <= 0.0):
            continue
        valid.append((n, series.to_list(), mean))

    if not valid:
        return pl.Series("reference", [None] * len(annual_wide), dtype=pl.Float64)

    weights = [n.weight for n, _, _ in valid]
    anomalies = [
        [None if v is None else (v / mean if mode == "ratio" else v - mean) for v in values]
        for _, values, mean in valid
    ]
    columns = _align_to_common_period(anomalies, weights, mode)
    level = 0.0
    if mode == "difference":
        level = sum(w * mean for w, (_, _, mean) in zip(weights, valid, strict=True)) / sum(weights)

    ref: list[float | None] = []
    for row in zip(*columns, strict=True):
        total_w = 0.0
        total_v = 0.0
        for w, v in zip(weights, row, strict=True):
            if v is not None:
                total_v += w * v
                total_w += w
        ref.append(level + total_v / total_w if total_w > 0 else None)

    return pl.Series("reference", ref, dtype=pl.Float64)


def compute_q_series(
    candidate: pl.Series,
    reference: pl.Series,
    mode: CorrectionMode = "ratio",
) -> pl.Series:
    """Compute the Q-series used as input to the SNHT.

    ratio mode (precipitation, Eq. 2 González-Rouco 2001):
        q_i = (P_i / P̄) / G_i  — null where candidate, reference, or means are zero.

    difference mode (temperature):
        q_i = T_i - G_i  — null where either value is null.
    """
    cand_vals = candidate.to_list()
    ref_vals = reference.to_list()

    q: list[float | None] = []
    if mode == "ratio":
        valid_cand = [v for v in cand_vals if v is not None]
        p_mean = sum(valid_cand) / len(valid_cand) if valid_cand else None
        for p, g in zip(cand_vals, ref_vals, strict=True):
            if p is None or g is None or p_mean is None or p_mean == 0 or g == 0:
                q.append(None)
            else:
                q.append((p / p_mean) / g)
    else:
        for p, g in zip(cand_vals, ref_vals, strict=True):
            q.append(p - g if p is not None and g is not None else None)

    return pl.Series("q", q)


def compute_correction_factor(
    q_series: pl.Series,
    years: pl.Series,
    break_year: int,
    mode: CorrectionMode = "ratio",
) -> float:
    """Compute the correction factor to align the pre-break segment with post-break.

    ratio mode (precipitation, Eq. 5 González-Rouco 2001):
        f = q̄_after / q̄_before  — multiplicative factor, neutral value 1.0.

    difference mode (temperature):
        f = q̄_after - q̄_before  — additive offset, neutral value 0.0.
    """
    q_vals = q_series.to_list()
    y_vals = years.to_list()

    before = [q for q, y in zip(q_vals, y_vals, strict=True) if y < break_year and q is not None]
    after = [q for q, y in zip(q_vals, y_vals, strict=True) if y >= break_year and q is not None]

    if not before or not after:
        return 1.0 if mode == "ratio" else 0.0

    q_before = sum(before) / len(before)
    q_after = sum(after) / len(after)

    if mode == "ratio":
        return q_after / q_before if q_before > _NEAR_ZERO else 1.0
    return q_after - q_before


def apply_correction(
    annual_series: pl.Series,
    years: pl.Series,
    break_year: int,
    factor: float,
    mode: CorrectionMode = "ratio",
) -> pl.Series:
    """Apply correction to all annual values before break_year.

    ratio mode: multiplies pre-break values by factor.
    difference mode: adds factor to pre-break values.
    Null values and post-break values are left unchanged.
    """
    corrected: list[float | None] = []
    for val, year in zip(annual_series.to_list(), years.to_list(), strict=True):
        if val is None:
            corrected.append(None)
        elif year < break_year:
            corrected.append(val * factor if mode == "ratio" else val + factor)
        else:
            corrected.append(val)
    return pl.Series(annual_series.name, corrected)
