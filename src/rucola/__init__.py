"""Homogenization toolbox for climate station data."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from numbers import Integral
from typing import TYPE_CHECKING, Any, Self, get_args

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import duckdb

import polars as pl

from rucola._algorithms import (
    _VALID_GROUPS,
    CorrectionMode,
    CorrelationMethod,
    GroupLabel,
    NeighborInfo,
    _describe_columns,
    apply_correction,
    build_correlation_cache,
    build_distance_cache,
    build_reference_series,
    compute_correction_factor,
    compute_q_series,
    select_neighbors,
)
from rucola._final_check import final_check
from rucola._homogeneity import (
    BuishandTest,
    EasterlingPetersonTest,
    HomogenizationTest,
    PettittTest,
    SNHTTest,
    StarsTest,
    TestResult,
    WorsleyTest,
)
from rucola._input import InputSchema, _read_table, _rename_columns
from rucola._normalization import (  # noqa: F401
    BreakInfo,
    BreakPredicate,
    ConsensusRule,
    MagnitudeAbove,
    NeighborCountAbove,
    NormalizationConfig,
    NSignificantAbove,
    SignalAbove,
    StationIn,
    StepIn,
    TestSignificant,
    YearBetween,
    supported_values,
)
from rucola._preprocessing import _check_columns, _clean_dates, _clean_values
from rucola._progress import progress_bar
from rucola._results import (
    CorrectionRecord,
    DetectionRecord,
    DetectionResult,
    HomogenizationResult,  # noqa: F401
    StationDetection,
    StationResult,  # noqa: F401
    _package_version,
    _plain,
)
from rucola._significance import RankBy, p_value, strength, strongest  # noqa: F401
from rucola._stability import stability
from rucola.preprocessing import (  # noqa: F401
    compute_annual_means,
    compute_annual_totals,
    compute_monthly_means,
    compute_monthly_totals,
    winsorize_outliers,
)

_STATION_ID_SAMPLE_SIZE = 5
_MIN_OVERLAP_YEARS = 3  # two points always correlate with r = ±1
_MIN_TEST_VALUES = 4  # the tests report no break for shorter series
_LAT_MIN, _LAT_MAX = -90.0, 90.0
_LON_MIN, _LON_MAX = -180.0, 180.0
_BUILTIN_TESTS = {
    t.__name__: t for t in (SNHTTest, BuishandTest, PettittTest, WorsleyTest, EasterlingPetersonTest, StarsTest)
}
_RUNTIME_ONLY = ("progress", "on_step")  # not part of what a run computes


def _test_to_dict(test: HomogenizationTest) -> dict:
    d: dict = {"class": type(test).__name__}
    # A custom test need not have the attributes of the base class, or numbers in them
    for key in ("alpha", "min_years_from_end", "min_relative_signal"):
        value = _plain(getattr(test, key, None))
        if value is None or isinstance(value, int | float | str):
            d[key] = value
    if isinstance(test, StarsTest):
        d["l"] = _plain(test.l)
    return d


def _test_from_dict(d: dict) -> HomogenizationTest:
    kwargs = dict(d)
    name = kwargs.pop("class")
    if name not in _BUILTIN_TESTS:
        msg = f"Cannot rebuild the test {name!r}; only {sorted(_BUILTIN_TESTS)} can be loaded."
        raise ValueError(msg)
    return _BUILTIN_TESTS[name](**kwargs)


# ---------------------------------------------------------------------------
# Internal state tracking across the 6-step procedure
# ---------------------------------------------------------------------------


@dataclass
class _StationState:
    station_id: str
    annual_original: pl.Series
    annual_current: pl.Series  # updated after each correction
    years: pl.Series
    _group: GroupLabel = field(default="", init=False, repr=False)
    corrections: list[CorrectionRecord] = field(default_factory=list)
    detections_by_step: dict[int, DetectionRecord] = field(default_factory=dict)
    neighbors_by_step: dict[int, list[NeighborInfo]] = field(default_factory=dict)

    @property
    def group(self) -> GroupLabel:
        return self._group

    @group.setter
    def group(self, value: GroupLabel) -> None:
        if value not in _VALID_GROUPS:
            msg = f"Invalid group {value!r}. Must be one of {sorted(_VALID_GROUPS - {''})}"
            raise ValueError(msg)
        self._group = value


# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """Configuration for the González-Rouco six-step detection procedure.

    Parameters
    ----------
    tests :
        Homogeneity tests to run at each step. Defaults to ``[SNHTTest()]``.
        Pass multiple tests for consensus detection.
    mode :
        ``"ratio"`` (multiplicative, precipitation) or ``"difference"``
        (additive, temperature).
    run_consensus :
        How many tests must agree to classify a station as inhomogeneous
        during the six-step procedure. ``"majority"`` (default),
        ``"any"`` (most sensitive), or ``"unanimous"``.
        ``"strongest_signal"`` is accepted but treated as ``"any"`` at
        detection time; its special tiebreak behaviour only applies in
        :class:`NormalizationConfig`.
    min_series_years :
        Minimum non-null annual values required to process a station (default: 20).
    max_gap_years :
        Stations with a consecutive null gap exceeding this are excluded.
    max_neighbors :
        Maximum number of reference stations (default: 10). With
        ``target_neighbors_per_year`` there can be more.
    min_correlation :
        Minimum Pearson correlation to include a neighbor (default: 0.5).
    correlation_method :
        What is correlated to select and weight neighbors. ``"raw"`` (default)
        uses the annual values, ``"first_difference"`` their year-to-year
        changes (Peterson & Easterling 1994), in which a break affects only one
        value. Differences are only taken between consecutive calendar years.
    min_overlap_years :
        Minimum number of years two stations need in common for a correlation
        (default: 10, at least 3). With ``"first_difference"`` it counts the
        common differences.
    min_neighbors :
        Minimum number of neighbors needed to test a station (default: 1). At
        most ``max_neighbors``.
    max_distance_km :
        Search radius for neighbors in km. ``None`` disables the filter.
    break_window_years :
        With several tests: the tests counted for ``run_consensus`` must put
        their break years within this many years of each other. The break year
        is then taken from the largest such group. ``None`` (default) counts
        every test that finds a break, whatever the year. With a window, a
        station with two breaks can be classified homogeneous because the tests
        each find a different one.
    rank_by :
        With several tests: which one gives the break year. ``"relative_signal"``
        (default) takes the highest statistic relative to its critical value,
        which favors some tests, above all SNHT. ``"p_value"`` takes the smallest
        :func:`~rucola.p_value`, which is comparable between tests, but in
        simulations it located breaks clearly less accurately when Pettitt was
        combined with SNHT or Worsley. It helped only for Buishand with
        Pettitt, without either of them.
    station_ids :
        Report only these stations. All stations are still processed and remain
        available as references, so a station's result is the same as in a run
        over all of them. Unknown IDs raise a ``ValueError``.
    progress :
        Show a ``tqdm`` progress bar (default: ``False``). Requires
        ``pip install rucola[tqdm]``; without it a warning is issued and the
        run continues without a bar.
    on_step :
        Optional callback ``on_step(step, description)``, called each time a
        step finishes. It receives 2 to 6 as those steps are about to start,
        then 7 with the description ``"done"``. It is never called with 1.
        The final check runs before the call with 7 and has none of its own.
    final_check :
        Test every correction once more after the six steps, drop those that no
        break within two years confirms, and estimate the others again (default:
        ``False``). This is not part of González-Rouco et al. (2001). It corrects
        far fewer stations that have no break, but also drops some true
        corrections; see [the final check](../guide/algorithm.md#final-check).
        The dropped corrections are listed in
        ``StationResult.dropped_by_final_check``.
    target_neighbors_per_year :
        Add reference stations beyond ``max_neighbors`` where records have gaps
        (default: 0, off). The ``max_neighbors`` best correlated are kept; then,
        going on down the ranking, a station is added if it has data in a year of
        the candidate in which fewer than this many of the chosen ones have data.
        It is a target, not a requirement: years that cannot reach it are still
        used, and no station is left untested because of it (unlike with
        ``min_neighbors``, which counts the neighbors of a station as a whole).
        Added stations meet ``min_correlation``, ``min_overlap_years`` and
        ``max_distance_km`` like the others. González-Rouco et al. (2001) use 5
        to 10 references, so this departs from the paper. 5 is the value
        studied; see [years with few
        neighbors](../guide/algorithm.md#years-with-few-neighbors) for when it
        helps and when it does harm.

    """

    tests: list[HomogenizationTest] | None = None
    mode: CorrectionMode = "ratio"
    run_consensus: ConsensusRule = "majority"
    min_series_years: int = 20
    max_gap_years: int | None = None
    max_neighbors: int = 10
    min_correlation: float = 0.5
    max_distance_km: float | None = None
    station_ids: list[str] | None = None
    progress: bool = False
    on_step: Callable[[int, str], None] | None = None
    # Newer fields go last, so that positional arguments keep their meaning
    correlation_method: CorrelationMethod = "raw"
    min_overlap_years: int = 10
    min_neighbors: int = 1
    break_window_years: int | None = None
    rank_by: RankBy = "relative_signal"
    final_check: bool = False
    target_neighbors_per_year: int = 0

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict, without ``progress`` and ``on_step``.

        ``tests`` lists the tests that run, so the default appears as SNHT.
        """
        d = {f.name: _plain(getattr(self, f.name)) for f in fields(self) if f.name not in _RUNTIME_ONLY}
        d["tests"] = [_test_to_dict(t) for t in self.tests or [SNHTTest()]]
        d["station_ids"] = None if d["station_ids"] is None else [str(s) for s in d["station_ids"]]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> RunConfig:
        """Deserialise from a dict produced by to_dict. Missing keys keep their default.

        Only the built-in tests can be rebuilt.
        """
        unknown = sorted(set(d) - ({f.name for f in fields(cls)} - set(_RUNTIME_ONLY)))
        if unknown:
            msg = f"Unknown RunConfig key(s): {unknown}"
            raise ValueError(msg)
        kwargs = dict(d)
        if kwargs.get("tests") is not None:
            kwargs["tests"] = [_test_from_dict(t) for t in kwargs["tests"]]
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class Rucola:
    """Homogenization toolbox for climate station data.

    Implements the six-step quality control and homogenization procedure from
    González-Rouco et al. (2001), with six pluggable breakpoint tests
    (SNHT, Buishand, Pettitt, Worsley, Easterling–Peterson, STARS) and an
    iteratively refined reference pool.

    Each instance represents one parameter (e.g. precipitation_height).
    Use the ``from_*`` class methods to load data from different sources.

    Minimum required columns
    ------------------------
    stations : station_id (str), latitude (float), longitude (float)
    values   : station_id (str), date (date/datetime, or integer year), value (float)

    Columns with other names are mapped with an ``InputSchema``. See
    [Input data](../guide/quickstart.md#input-data) for all columns and types.

    Missing values are null or NaN; infinite values are rejected. Rows may be
    in any order: they are sorted by station and date on load.

    A ``parameter`` column in ``values`` is optional. If present, it must hold
    only one distinct non-null value.

    References
    ----------
    González-Rouco et al. (2001), J. Climate 14(5):964–978.
        https://doi.org/10.1175/1520-0442(2001)014<0964:QCAHOP>2.0.CO;2
    Alexandersson (1986), J. Climatol. 6(6):661–675.
    Alexandersson & Moberg (1997), Int. J. Climatol. 17(1):25–34.
    Hanssen-Bauer & Førland (1994), J. Climate 7(7):1001–1013.

    """

    STATIONS_REQUIRED: frozenset[str] = frozenset({"station_id", "latitude", "longitude"})
    VALUES_REQUIRED: frozenset[str] = frozenset({"station_id", "date", "value"})

    def __init__(
        self,
        values: pl.DataFrame,
        stations: pl.DataFrame | None = None,
        parameter: str | None = None,
    ) -> None:
        """Initialise directly from pre-loaded DataFrames. Prefer ``from_*`` class methods."""
        _check_columns(values, self.VALUES_REQUIRED, "values")
        values = _clean_dates(_clean_values(values)).sort("station_id", "date", maintain_order=True)
        # Mixed parameters also give duplicate dates, so report them first
        self._check_single_parameter(values)
        self._check_duplicate_dates(values)

        if stations is not None:
            _check_columns(stations, self.STATIONS_REQUIRED, "stations")
            stations = stations.with_columns(
                pl.col(c).fill_nan(None) for c in ("latitude", "longitude") if stations[c].dtype.is_float()
            )
            self._check_station_coverage(values, stations)
            self._check_stations(stations)
            self.stations: pl.DataFrame = stations
        else:
            station_ids = values["station_id"].unique().sort().to_list()
            self.stations = pl.DataFrame({"station_id": station_ids})

        self.values = values
        self.parameter = parameter or "unspecified"

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_duckdb(  # noqa: PLR0913
        cls,
        path: str | Path | duckdb.DuckDBPyConnection,
        parameter: str | None = None,
        stations_table: str | None = "stations",
        values_table: str = "values",
        *,
        schema: InputSchema | None = None,
        parameter_filter: str | None = None,
    ) -> Self:
        """Load from a DuckDB file or an open DuckDB connection.

        Only reads, and only the columns that rucola uses (see
        [Input data](../guide/quickstart.md#input-data)). Requires
        ``pip install rucola[duckdb]``.

        Parameters
        ----------
        path :
            Path to a .duckdb file, which is opened read-only and closed again,
            or an open connection, which is left open with its settings as they
            were. Through a connection you can read in-memory and attached
            databases, temporary tables, registered DataFrames and views, e.g.
            over Parquet or CSV files.
        parameter :
            Label for the parameter stored in this instance (e.g.
            ``"precipitation_height"``). Pure metadata; it selects no rows.
            Defaults to ``parameter_filter``.
        stations_table :
            Name of the stations table or view (default: ``"stations"``). Pass
            ``None`` to run without station metadata.
        values_table :
            Name of the values table or view (default: ``"values"``). Both
            names are written as in SQL: ``table``, ``schema.table`` or
            ``database.schema.table``. A part containing a dot must be
            double-quoted (``'"obs.v2"'``). They name tables, not expressions
            such as ``read_parquet(...)``; create a view for those.
        schema :
            Names of the columns, if they differ from rucola's.
        parameter_filter :
            Load only the rows of the values table whose parameter column
            (``InputSchema.parameter``) equals this text.

        Raises
        ------
        ValueError
            If a table or column is missing, or ``parameter_filter`` matches no
            rows.

        """
        try:
            import duckdb  # noqa: PLC0415
            import pyarrow  # noqa: F401, ICN001, PLC0415  # needed by DuckDB's .pl()
        except ImportError as e:
            msg = "DuckDB and PyArrow are required for from_duckdb(). Install them with: pip install rucola[duckdb]"
            raise ImportError(msg) from e
        schema = schema or InputSchema()
        connection = (
            nullcontext(path)
            if isinstance(path, duckdb.DuckDBPyConnection)
            else duckdb.connect(os.fspath(path), read_only=True)
        )
        with connection as con:
            values = _read_table(con, values_table, schema, "values", parameter_filter)
            stations = _read_table(con, stations_table, schema, "stations") if stations_table else None
        return cls._cast(values, stations, parameter=parameter or parameter_filter)

    @classmethod
    def from_csv(
        cls,
        values_path: str | Path,
        stations_path: str | Path | None = None,
        parameter: str | None = None,
        *,
        schema: InputSchema | None = None,
    ) -> Self:
        """Load from CSV files.

        Pre-filter ``values`` to a single parameter before calling this method.
        ``stations_path`` is optional; omit it to run without station metadata.
        ``schema`` names the columns, if they differ from rucola's; see
        [Input data](../guide/quickstart.md#input-data).
        """
        values = pl.read_csv(str(values_path), try_parse_dates=True)
        stations = pl.read_csv(str(stations_path), try_parse_dates=True) if stations_path else None
        return cls.from_polars(values, stations, parameter=parameter, schema=schema)

    @classmethod
    def from_polars(
        cls,
        values: pl.DataFrame,
        stations: pl.DataFrame | None = None,
        parameter: str | None = None,
        *,
        schema: InputSchema | None = None,
    ) -> Self:
        """Load from Polars DataFrames.

        Pre-filter ``values`` to a single parameter before calling this method.
        ``stations`` is optional; omit it to run without station metadata.
        ``schema`` names the columns, if they differ from rucola's; see
        [Input data](../guide/quickstart.md#input-data).
        """
        schema = schema or InputSchema()
        values = _rename_columns(values, schema, "values")
        if stations is not None:
            stations = _rename_columns(stations, schema, "stations")
        return cls._cast(values, stations, parameter=parameter)

    # ------------------------------------------------------------------
    # Core 6-step procedure
    # ------------------------------------------------------------------

    def run(  # noqa: C901, PLR0912, PLR0915
        self,
        config: RunConfig | None = None,
    ) -> DetectionResult:
        """Run the González-Rouco (2001) six-step homogenization procedure.

        Overview
        --------
        Step 0 (preparation): check that ``values`` has at most one record per
        station and year, then pivot it to one column per station. Stations with
        fewer than ``min_series_years`` non-null years, or with a gap longer than
        ``max_gap_years``, are labelled INSUFFICIENT_DATA and left out.
        ``run()`` neither winsorizes nor aggregates: do that beforehand with
        the functions in ``rucola.preprocessing``, e.g. ``winsorize_outliers``
        on monthly totals and then ``compute_annual_totals`` /
        ``compute_annual_means``.

        Steps 1–6 iteratively refine the reference station pool and apply
        corrections. Each step tests a subset of candidate stations using a
        progressively more reliable set of reference stations:

          Step 1 – First assessment.  ALL vs ALL.
                   → groups H1 (homogeneous) and I1 (inhomogeneous).
                   I1 is corrected for use as reference only.

          Step 2 – Adjusted references.  Original ALL vs (H1 + corrected I1).
                   → groups H2, I2.
                   Corrections applied to I2.

          Step 3 – Test corrected I2 series.  corr(I2) vs (H2 + corr(I2)).
                   → groups HC3 (corrected, now homogeneous), IC3 (still inhomogeneous).

          Step 4 – Only homogeneous references.  ALL vs (H2 + HC3).
                   → groups H4, HC4, I4, IC4.
                   Corrections applied to I4.

          Step 5 – Test the corrected I4 series.  corr(I4) vs (H4 + HC4).
                   → groups HC5, IC5.

          Step 6 – Double-break correction.  (IC4 + IC5) vs (H4 + HC4 + HC5).
                   From the original series, discarding the earlier correction.
                   Two-pass: first correct the later break on the post-first-break
                   sub-series, then correct the earlier break on the full series.
                   → groups HCC6 or ICC6. If the passes do not give two
                   corrections, the one of step 2 or 4 is kept (IC4, IC5).

        Final check (only with ``RunConfig(final_check=True)``, not in the paper):
        each correction is tested again on the original series with the other
        corrections of the station applied, against references from the corrected
        series of all stations. Corrections without a break within two years are
        dropped, the weakest first, and the others estimated again. This repeats
        until nothing is dropped. A station that loses a correction is labelled
        by one more test of its series.

        A station that cannot be tested at a step (fewer than ``min_neighbors``
        neighbors in the pool, or a Q-series too short for the tests) does not
        join that step's homogeneous references. It is labelled UNTESTABLE
        unless a later step tests it; at step 6 it stays IC4 or IC5.

        Parameters
        ----------
        config :
            Run configuration. Defaults to ``RunConfig()`` if not provided.

        Returns
        -------
        DetectionResult
            Raw detection data for all stations. Call ``.normalize()`` to
            obtain a ``HomogenizationResult`` with corrections applied.

        """
        cfg = config or RunConfig()
        self._check_neighbor_options(cfg)
        if cfg.rank_by not in get_args(RankBy):
            msg = f"rank_by must be one of {get_args(RankBy)}, got {cfg.rank_by!r}."
            raise ValueError(msg)
        if cfg.break_window_years is not None and cfg.break_window_years < 0:
            msg = f"break_window_years must be None or >= 0, got {cfg.break_window_years!r}."
            raise ValueError(msg)
        self._check_station_ids(cfg.station_ids)

        _pbar = progress_bar(cfg.progress, total=6, desc="step 1/6", unit="step")

        if cfg.max_distance_km is not None and "latitude" not in self.stations.columns:
            msg = "max_distance_km requires a stations DataFrame with latitude/longitude columns."
            raise ValueError(msg)

        # ── Resolve tests and derive min_years_from_end ───────────────────
        _tests = cfg.tests or [SNHTTest()]
        min_years_from_end = max(t.min_years_from_end for t in _tests)

        # ── Parameter consistency check ───────────────────────────────────
        min_detectable = 2 * min_years_from_end + 1
        if cfg.min_series_years < min_detectable:
            msg = (
                f"min_series_years={cfg.min_series_years} is below the minimum detectable series length "
                f"({min_detectable} = 2 * min_years_from_end + 1 = 2 * {min_years_from_end} + 1). "
                "No break could ever pass the edge-effect guard. "
                f"Set min_series_years >= {min_detectable} or lower min_years_from_end."
            )
            raise ValueError(msg)

        # ── Step 0: validate resolution and pivot to wide ────────────────
        if self.values.is_empty():
            msg = "`values` is empty: there is nothing to homogenize."
            raise ValueError(msg)
        self._check_annual_resolution(self.values)
        annual_wide_base = (
            self.values.with_columns(pl.col("date").dt.year().alias("year"))
            .select("station_id", "year", "value")
            .pivot(on="station_id", index="year", values="value", aggregate_function="first")
            .sort("year")
        )
        years = annual_wide_base["year"]

        candidate_ids = [sid for sid in self.stations["station_id"].to_list() if sid in annual_wide_base.columns]

        # ── Pre-filter: series length and gap checks ──────────────────────
        def _max_gap(sid: str) -> int:
            best, cur = 0, 0
            for v in annual_wide_base[sid].to_list():
                cur = cur + 1 if v is None else 0
                best = max(best, cur)
            return best

        insufficient_ids: list[str] = []
        filtered: list[str] = []
        for sid in candidate_ids:
            col = annual_wide_base[sid]
            too_short = col.drop_nulls().len() < cfg.min_series_years
            gapped = cfg.max_gap_years is not None and _max_gap(sid) > cfg.max_gap_years
            if too_short or gapped:
                insufficient_ids.append(sid)
            else:
                filtered.append(sid)
        candidate_ids = filtered

        # Initialise per-station state
        states: dict[str, _StationState] = {
            sid: _StationState(
                station_id=sid,
                annual_original=annual_wide_base[sid],
                annual_current=annual_wide_base[sid],
                years=years,
            )
            for sid in candidate_ids
        }

        # ── helpers ──────────────────────────────────────────────────────

        def build_wide() -> pl.DataFrame:
            data: dict = {"year": years.to_list()}
            for sid in candidate_ids:
                data[sid] = states[sid].annual_current.to_list()
            return pl.DataFrame(data)

        _dist_cache = build_distance_cache(self.stations) if cfg.max_distance_km is not None else None

        def correlations(wide: pl.DataFrame, for_ids: list[str] | None = None) -> dict[str, dict[str, float]]:
            return build_correlation_cache(wide, cfg.min_overlap_years, cfg.correlation_method, for_ids)

        def neighbors_for(
            cid: str, wide: pl.DataFrame, ref_ids: set[str], corr_cache: dict[str, dict[str, float]]
        ) -> list[NeighborInfo]:
            return select_neighbors(
                cid,
                self.stations,
                wide,
                max_neighbors=cfg.max_neighbors,
                min_correlation=cfg.min_correlation,
                max_distance_km=cfg.max_distance_km,
                min_overlap_years=cfg.min_overlap_years,
                allowed_ids=ref_ids,
                dist_cache=_dist_cache,
                corr_cache=corr_cache,
                correlation_method=cfg.correlation_method,
                min_neighbors=cfg.min_neighbors,
                target_neighbors_per_year=cfg.target_neighbors_per_year,
            )

        def _advance(step: int, desc: str) -> None:
            if _pbar is not None:
                _pbar.set_description(desc)
                _pbar.update(1)
            if cfg.on_step is not None:
                cfg.on_step(step, desc)

        n_tests = len(_tests)
        # "any" / "strongest_signal" — at detection time both require at least one inhomogeneous test
        n_required = {"unanimous": n_tests, "majority": n_tests // 2 + 1}.get(cfg.run_consensus, 1)

        def _agreeing(tr_list: list[TestResult]) -> list[TestResult]:
            """Return the tests that find a break, with a window those that agree on the year."""
            sig = [tr for t, tr in zip(_tests, tr_list, strict=False) if t.is_inhomogeneous(tr)]
            window = cfg.break_window_years
            if window is None or not sig:
                return sig
            groups = [[r for r in sig if 0 <= r.break_year - first.break_year <= window] for first in sig]
            size = max(len(g) for g in groups)
            best = strongest((strongest(g, cfg.rank_by) for g in groups if len(g) == size), cfg.rank_by)
            return next(g for g in groups if len(g) == size and best in g)

        def _meets_consensus(tr_list: list[TestResult]) -> bool:
            return len(_agreeing(tr_list)) >= n_required

        def _can_test(q: pl.Series) -> bool:
            """Whether enough tests could find a break in q to reach consensus."""
            n = q.len() - q.null_count()
            return sum(n >= max(_MIN_TEST_VALUES, 2 * t.min_years_from_end) for t in _tests) >= n_required

        def _resolve_break(tr_list: list[TestResult]) -> int | None:
            sig = _agreeing(tr_list)
            return strongest(sig, cfg.rank_by).break_year if sig else None

        def run_tests_for(
            test_ids: list[str],
            ref_ids: set[str],
            step: int,
            adjusted: dict[str, pl.Series] | None = None,
        ) -> dict[str, tuple[list[TestResult], list[NeighborInfo], pl.Series]]:
            """Run all tests for each station; store results in state.

            ``adjusted`` replaces the series of these stations where they serve
            as references, but not where they are tested. Stations that cannot
            be tested are missing from the returned dict.
            """
            adjusted = adjusted or {}
            current = build_wide()
            reference = current.with_columns(s.alias(sid) for sid, s in adjusted.items())
            # A station without an adjusted series is tested in the reference frame
            # itself, so these stations share one cache
            shared_cache = correlations(reference, [s for s in test_ids if s not in adjusted])
            results: dict[str, tuple[list[TestResult], list[NeighborInfo], pl.Series]] = {}
            for cid in test_ids:
                if cid not in current.columns:
                    continue
                if cid in adjusted:
                    wide = reference.with_columns(current[cid])
                    corr_cache = correlations(wide, [cid])
                else:
                    wide, corr_cache = reference, shared_cache
                nbrs = neighbors_for(cid, wide, ref_ids, corr_cache)
                if not nbrs:
                    continue
                ref = build_reference_series(wide, nbrs, cfg.mode)
                q = compute_q_series(wide[cid], ref, cfg.mode)
                if not _can_test(q):
                    continue
                tr_list = [t.detect_past_edges(q, years) for t in _tests]
                states[cid].neighbors_by_step[step] = nbrs
                results[cid] = (tr_list, nbrs, q)
            return results

        def correct_stations(
            test_results: dict[str, tuple[list[TestResult], list[NeighborInfo], pl.Series]],
            ids_to_correct: set[str],
            step: int,
            *,
            apply: bool = True,
        ) -> None:
            """Apply correction if any test detects inhomogeneity; store DetectionRecord.

            With ``apply=False`` the break is only recorded.
            """
            for cid in ids_to_correct:
                if cid not in test_results:
                    continue
                tr_list, _, q = test_results[cid]
                is_inh = _meets_consensus(tr_list)
                break_year = _resolve_break(tr_list)
                neutral = 1.0 if cfg.mode == "ratio" else 0.0
                applied = apply and is_inh and break_year is not None
                if is_inh and break_year is not None:
                    values = supported_values(q, years, tr_list, break_year)
                    f = compute_correction_factor(values, years, break_year, cfg.mode)
                else:
                    f = neutral
                if applied:
                    states[cid].annual_current = apply_correction(
                        states[cid].annual_current, years, break_year, f, cfg.mode
                    )
                    states[cid].corrections.append(CorrectionRecord(step=step, break_year=break_year, factor=f))
                states[cid].detections_by_step[step] = DetectionRecord(
                    step=step,
                    break_year=break_year,
                    factor=f,
                    test_results=tr_list,
                    was_applied=applied,
                    q_series=q.to_list() if applied else None,
                )

        # A station that could not be tested at a step is UNTESTABLE, not
        # homogeneous, so it does not join that step's homogeneous references.
        # A later step that can test it replaces the label.

        def classify(
            test_ids: list[str],
            results: dict[str, tuple[list[TestResult], list[NeighborInfo], pl.Series]],
            labels: tuple[GroupLabel, GroupLabel],
        ) -> tuple[set[str], set[str]]:
            """Label the stations and return the homogeneous and inhomogeneous ones."""
            homogeneous: set[str] = set()
            inhomogeneous: set[str] = set()
            for sid in test_ids:
                if sid not in results:
                    states[sid].group = "UNTESTABLE"
                elif _meets_consensus(results[sid][0]):
                    inhomogeneous.add(sid)
                    states[sid].group = labels[1]
                else:
                    homogeneous.add(sid)
                    states[sid].group = labels[0]
            return homogeneous, inhomogeneous

        # ── Step 1 ────────────────────────────────────────────────────────
        all_ids = set(candidate_ids)
        r1 = run_tests_for(candidate_ids, all_ids, step=1)
        h1, i1 = classify(candidate_ids, r1, ("H1", "I1"))

        # The step 1 corrections only improve the reference series of step 2
        correct_stations(r1, i1, step=1, apply=False)
        adjusted1: dict[str, pl.Series] = {}
        for sid in i1:
            record = states[sid].detections_by_step[1]
            if record.break_year is not None:
                adjusted1[sid] = apply_correction(
                    states[sid].annual_current, years, record.break_year, record.factor, cfg.mode
                )
        _advance(2, f"step 2/6 — {len(candidate_ids)} stations vs corrected pool")

        # ── Step 2 ────────────────────────────────────────────────────────
        ref2 = h1 | i1
        r2 = run_tests_for(candidate_ids, ref2, step=2, adjusted=adjusted1)
        h2, i2 = classify(candidate_ids, r2, ("H2", "I2"))

        correct_stations(r2, i2, step=2)
        _advance(3, f"step 3/6 — {len(i2)} corrected stations re-tested")

        # ── Step 3 ────────────────────────────────────────────────────────
        corrected_i2 = i2
        ref3 = h2 | corrected_i2
        r3 = run_tests_for(list(corrected_i2), ref3, step=3)
        hc3, _ic3 = classify(list(corrected_i2), r3, ("HC3", "IC3"))

        # No corrections in step 3 (classification only, corrections already done in step 2)
        _advance(4, f"step 4/6 — {len(candidate_ids)} stations vs homogeneous references")

        # ── Step 4 ────────────────────────────────────────────────────────
        # Every station: also those that could not be tested at step 2.
        ref4 = h2 | hc3
        r4 = run_tests_for(candidate_ids, ref4, step=4)
        h4, i4 = classify([s for s in candidate_ids if s not in corrected_i2], r4, ("H4", "I4"))
        hc4, ic4 = classify(list(corrected_i2), r4, ("HC4", "IC4"))

        correct_stations(r4, i4, step=4)
        # Only recorded: this break decides where step 6 starts for IC4
        correct_stations(r4, ic4, step=4, apply=False)
        _advance(5, f"step 5/6 — {len(i4)} remaining inhomogeneous stations")

        # ── Step 5 ────────────────────────────────────────────────────────
        ref5 = h4 | hc4
        r5 = run_tests_for(list(i4), ref5, step=5)
        hc5, ic5 = classify(list(i4), r5, ("HC5", "IC5"))

        # Step 5 tests the corrected I4 series. A further break is not corrected
        # here: those stations (IC5) go to step 6.
        correct_stations(r5, i4, step=5, apply=False)
        _advance(6, f"step 6/6 — double-break correction for {len(ic4 | ic5)} stations")

        # ── Step 6 ────────────────────────────────────────────────────────
        # For IC4 and IC5: two-break correction, starting again from the original series.
        # Pass 6a: omit data before the earlier known break, test post-break sub-series.
        # Pass 6b: with the second break corrected, test full series for first break.
        double_break_ids = ic4 | ic5
        ref6 = h4 | hc4 | hc5

        years_list = years.to_list()

        for cid in double_break_ids:
            state = states[cid]
            # The correction applied so far, and the further break found after it
            further = r5[cid] if cid in ic5 else r4[cid]
            known = [c.break_year for c in state.corrections]
            if (year := _resolve_break(further[0])) is not None:
                known.append(year)
            if not known:
                continue
            first_break = min(known)

            # find the index in years where the post-first-break segment starts
            start_idx = next((i for i, y in enumerate(years_list) if y >= first_break), None)
            if start_idx is None or (len(years_list) - start_idx) < 2 * min_years_from_end:
                continue

            # Both corrections are estimated here, on the original series. What was
            # applied so far is kept in case the two passes do not find two breaks.
            prior_series, prior_corrections = state.annual_current, list(state.corrections)
            prior_records = {s: (r.was_applied, r.q_series) for s, r in state.detections_by_step.items()}
            state.annual_current = state.annual_original
            state.corrections.clear()
            for record in state.detections_by_step.values():
                record.was_applied, record.q_series = False, None

            # --- 6a: test only the post-first-break portion ---
            _wide_cols = set(build_wide().columns)
            partial_wide = pl.DataFrame(
                {"year": years_list[start_idx:]}
                | {sid: states[sid].annual_current[start_idx:].to_list() for sid in candidate_ids if sid in _wide_cols},
            )
            nbrs6a = neighbors_for(cid, partial_wide, ref6, correlations(partial_wide, [cid]))
            ref_6a = build_reference_series(partial_wide, nbrs6a, cfg.mode)
            q_6a = compute_q_series(partial_wide[cid], ref_6a, cfg.mode)
            if nbrs6a and _can_test(q_6a):
                tr_6a = [t.detect_past_edges(q_6a, years[start_idx:]) for t in _tests]
                states[cid].neighbors_by_step[61] = nbrs6a
                inh_6a = _meets_consensus(tr_6a)
                br_6a = _resolve_break(tr_6a)
                neutral = 1.0 if cfg.mode == "ratio" else 0.0
                if inh_6a and br_6a is not None:
                    values = supported_values(q_6a, years[start_idx:], tr_6a, br_6a)
                    f_6a = compute_correction_factor(values, years[start_idx:], br_6a, cfg.mode)
                    states[cid].annual_current = apply_correction(
                        states[cid].annual_current,
                        years,
                        br_6a,
                        f_6a,
                        cfg.mode,
                    )
                    states[cid].corrections.append(CorrectionRecord(step=6, break_year=br_6a, factor=f_6a))
                else:
                    f_6a = neutral
                states[cid].detections_by_step[61] = DetectionRecord(
                    step=61,
                    break_year=br_6a,
                    factor=f_6a,
                    test_results=tr_6a,
                    was_applied=inh_6a,
                    q_series=[None] * start_idx + q_6a.to_list() if inh_6a else None,
                )

            # --- 6b: test full series to correct the first break ---
            wide6b = build_wide()
            # With the correlations of the series as corrected in 6a
            nbrs6b = neighbors_for(cid, wide6b, ref6, correlations(wide6b, [cid]))
            ref_6b = build_reference_series(wide6b, nbrs6b, cfg.mode)
            q_6b = compute_q_series(wide6b[cid], ref_6b, cfg.mode)
            if nbrs6b and _can_test(q_6b):
                tr_6b = [t.detect_past_edges(q_6b, years) for t in _tests]
                states[cid].neighbors_by_step[62] = nbrs6b
                inh_6b = _meets_consensus(tr_6b)
                br_6b = _resolve_break(tr_6b)
                neutral = 1.0 if cfg.mode == "ratio" else 0.0
                if inh_6b and br_6b is not None:
                    values = supported_values(q_6b, years, tr_6b, br_6b)
                    f_6b = compute_correction_factor(values, years, br_6b, cfg.mode)
                    states[cid].annual_current = apply_correction(
                        states[cid].annual_current,
                        years,
                        br_6b,
                        f_6b,
                        cfg.mode,
                    )
                    states[cid].corrections.append(CorrectionRecord(step=6, break_year=br_6b, factor=f_6b))
                else:
                    f_6b = neutral
                states[cid].detections_by_step[62] = DetectionRecord(
                    step=62,
                    break_year=br_6b,
                    factor=f_6b,
                    test_results=tr_6b,
                    was_applied=inh_6b,
                    q_series=q_6b.to_list() if inh_6b else None,
                )

            # HCC6 and ICC6 stand for two corrections. With fewer, the correction
            # of step 2 or 4 stays and so does the label IC4 or IC5.
            if len(state.corrections) < 2:  # noqa: PLR2004
                state.annual_current = prior_series
                state.corrections = prior_corrections
                for s, record in state.detections_by_step.items():
                    record.was_applied, record.q_series = prior_records.get(s, (False, None))
                continue

            # --- 6c: re-test the doubly-corrected series — González-Rouco (2001) §3.b.
            # HCC6 means "homogeneous after two corrections"; ICC6 means a residual
            # inhomogeneity (e.g. a third break) survives. Without this re-test every
            # IC4/IC5 station would silently become HCC6.
            wide6c = build_wide()
            ref_6c = build_reference_series(wide6c, nbrs6b, cfg.mode)
            q_6c = compute_q_series(wide6c[cid], ref_6c, cfg.mode)
            tr_6c = [t.detect_past_edges(q_6c, years) for t in _tests]
            still_inh = _meets_consensus(tr_6c)
            states[cid].detections_by_step[63] = DetectionRecord(
                step=63,
                break_year=_resolve_break(tr_6c),
                factor=1.0 if cfg.mode == "ratio" else 0.0,
                test_results=tr_6c,
                was_applied=False,
            )
            states[cid].group = "ICC6" if still_inh else "HCC6"

        # ── Final check (optional) ────────────────────────────────────────
        # Of the current frame: the check tests one station at a time against the same others
        columns: dict[str, Any] = {}

        def check_frame() -> pl.DataFrame:
            wide = build_wide()
            columns.update(_describe_columns(wide, cfg.min_overlap_years, cfg.correlation_method))
            return wide

        def retest(wide: pl.DataFrame, cid: str, series: pl.Series) -> tuple[pl.Series, list[TestResult]] | None:
            """Test `series` of station cid against the other columns of `wide`."""
            wide = wide.with_columns(series.alias(cid))
            own = _describe_columns(wide.select("year", cid), cfg.min_overlap_years, cfg.correlation_method)
            corr_cache = build_correlation_cache(
                wide, cfg.min_overlap_years, cfg.correlation_method, [cid], {**columns, **own}
            )
            nbrs = neighbors_for(cid, wide, all_ids, corr_cache)
            if not nbrs:
                return None
            q = compute_q_series(wide[cid], build_reference_series(wide, nbrs, cfg.mode), cfg.mode)
            if not _can_test(q):
                return None
            return q, [t.detect_past_edges(q, years) for t in _tests]

        def _found_year(tr_list: list[TestResult]) -> int | None:
            return _resolve_break(tr_list) if _meets_consensus(tr_list) else None

        def _weakness(q: pl.Series) -> Any:  # noqa: ANN401
            """Sort key of the evidence for any break in q."""
            best = strongest([t.detect(q, years) for t in _tests], cfg.rank_by)
            return strength(best) if cfg.rank_by == "p_value" else best.relative_signal

        if cfg.final_check:
            if _pbar is not None:
                _pbar.set_description("final check")
            final_check(states, cfg.mode, check_frame, retest, _found_year, _weakness)

        _advance(7, "done")
        if _pbar is not None:
            _pbar.close()

        # ── Build DetectionResult ─────────────────────────────────────────
        station_detections: dict[str, StationDetection] = {
            sid: StationDetection(
                station_id=sid,
                group=states[sid].group,
                annual_original=states[sid].annual_original,
                annual_corrected=states[sid].annual_current,
                years=years,
                detections_by_step=states[sid].detections_by_step,
                neighbors_by_step=states[sid].neighbors_by_step,
                corrections=states[sid].corrections,
            )
            for sid in candidate_ids
        }

        # Add pre-filtered stations with INSUFFICIENT_DATA label
        for sid in insufficient_ids:
            annual = annual_wide_base[sid]
            station_detections[sid] = StationDetection(
                station_id=sid,
                group="INSUFFICIENT_DATA",
                annual_original=annual,
                annual_corrected=annual,
                years=years,
            )

        if cfg.station_ids is not None:
            wanted = set(cfg.station_ids)
            station_detections = {sid: d for sid, d in station_detections.items() if sid in wanted}

        return DetectionResult(
            station_detections=station_detections,
            parameter=self.parameter,
            mode=cfg.mode,
            run_config=cfg.to_dict(),
            rucola_version=_package_version(),
        )

    # ------------------------------------------------------------------
    # Stability of the breaks
    # ------------------------------------------------------------------

    def stability(
        self,
        config: RunConfig | None = None,
        *,
        n_subsets: int = 20,
        drop: float = 0.1,
        window: int = 2,
        seed: int = 0,
    ) -> pl.DataFrame:
        """Report how often each break returns when some stations are left out.

        :meth:`run` is done on all stations and then again on ``n_subsets``
        random subsets of them, so this takes about ``n_subsets + 1`` times as
        long as one run. It only reports: nothing is filtered or changed. See
        [stability of the breaks](../guide/algorithm.md#stability-of-the-breaks)
        for how to read the result.

        Parameters
        ----------
        config :
            Configuration of every run. Defaults to ``RunConfig()``.
            ``station_ids`` limits the stations reported; all stations are still
            used and left out. ``progress`` shows one bar for all runs.
            ``on_step`` is not called. Custom tests must give the same result for
            the same series, or the shares differ between calls.
        n_subsets :
            Number of subsets (default: 20).
        drop :
            Share of the stations left out of each subset (default: 0.1),
            rounded to whole stations: at least one, and never all. Stations
            labelled INSUFFICIENT_DATA are not counted, as they are not used.
        window :
            A break returns in a subset if the station has a correction there
            within this many years of it (default: 2). One correction stands for
            one break only.
        seed :
            Seed for drawing the subsets. The same data, configuration and seed
            give the same result, in whatever order the stations are listed.

        Returns
        -------
        pl.DataFrame
            One row per correction of :meth:`run` (not of ``normalize()`` with
            another configuration), sorted by station and break year:

            - ``station_id``, ``break_year``, ``factor``: the correction in the
              run on all stations
            - ``share``: the share of the subsets containing the station in which
              the break returns; null if no subset contains it
            - ``n_subsets``: the number of subsets containing the station

        Raises
        ------
        ValueError
            If an argument is out of range, and as :meth:`run`.

        """
        return stability(self, config or RunConfig(), n_subsets=n_subsets, drop=drop, window=window, seed=seed)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_stations(self) -> int:
        """Number of stations in the dataset."""
        return len(self.stations)

    @property
    def date_range(self) -> tuple[str, str]:
        """Earliest and latest date in the values table as ISO strings."""
        d = self.values["date"]
        return str(d.min()), str(d.max())

    def __repr__(self) -> str:
        """Return a short summary string."""
        lo, hi = self.date_range
        return (
            f"Rucola(parameter={self.parameter!r}, "
            f"stations={self.n_stations}, "
            f"records={len(self.values):,}, "
            f"period={lo} – {hi})"  # noqa: RUF001
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_neighbor_options(cfg: RunConfig) -> None:
        """Raise on invalid options for choosing reference stations."""
        if cfg.correlation_method not in get_args(CorrelationMethod):
            msg = f"correlation_method must be one of {get_args(CorrelationMethod)}, got {cfg.correlation_method!r}."
            raise ValueError(msg)
        if not isinstance(cfg.min_overlap_years, Integral) or cfg.min_overlap_years < _MIN_OVERLAP_YEARS:
            msg = f"min_overlap_years must be an integer >= {_MIN_OVERLAP_YEARS}, got {cfg.min_overlap_years!r}."
            raise ValueError(msg)
        if not isinstance(cfg.min_neighbors, Integral) or not 1 <= cfg.min_neighbors <= cfg.max_neighbors:
            msg = (
                f"min_neighbors must be an integer from 1 to max_neighbors={cfg.max_neighbors}, "
                f"got {cfg.min_neighbors!r}."
            )
            raise ValueError(msg)
        if not isinstance(cfg.target_neighbors_per_year, Integral) or cfg.target_neighbors_per_year < 0:
            msg = f"target_neighbors_per_year must be an integer >= 0, got {cfg.target_neighbors_per_year!r}."
            raise ValueError(msg)

    def _check_station_ids(self, station_ids: list[str] | None) -> None:
        """Raise if `station_ids` names a station that is not in the data."""
        if station_ids is None:
            return
        known = set(self.stations["station_id"].to_list())
        unknown = sorted({str(s) for s in station_ids if s not in known})
        if unknown:
            suffix = " ..." if len(unknown) > _STATION_ID_SAMPLE_SIZE else ""
            msg = f"Unknown station_id(s) in station_ids: {unknown[:_STATION_ID_SAMPLE_SIZE]}{suffix}"
            raise ValueError(msg)

    @staticmethod
    def _check_duplicate_dates(values: pl.DataFrame) -> None:
        """Raise if any station has two records for the same date."""
        dup_ids = values.group_by("station_id", "date").len().filter(pl.col("len") > 1)["station_id"].unique().to_list()
        if dup_ids:
            n = len(dup_ids)
            sample = sorted(dup_ids)[:_STATION_ID_SAMPLE_SIZE]
            suffix = " ..." if n > _STATION_ID_SAMPLE_SIZE else ""
            msg = f"{n} station(s) in `values` have duplicate dates: {sample}{suffix}"
            if "parameter" not in values.columns:
                msg += ". A table that mixes several parameters can cause this."
            raise ValueError(msg)

    @staticmethod
    def _check_single_parameter(values: pl.DataFrame) -> None:
        """Raise if `values` contains more than one parameter value."""
        if "parameter" not in values.columns:
            return
        params = values["parameter"].drop_nulls().unique().to_list()
        if len(params) > 1:
            msg = (
                f"`values` contains multiple parameters: {sorted(params)!r}. "
                "Filter to a single parameter before loading, e.g. with `from_duckdb(parameter_filter=...)`."
            )
            raise ValueError(msg)

    @staticmethod
    def _check_annual_resolution(values: pl.DataFrame) -> None:
        """Raise if values contains more than one record per station per year."""
        max_per: int = (
            values.with_columns(pl.col("date").dt.year().alias("_year"))
            .group_by("station_id", "_year")
            .len()
            .select(pl.col("len").max().cast(pl.Int64))
            .item()
        )
        if max_per > 1:
            msg = (
                f"values has sub-annual resolution ({max_per} records per station-year). "
                "Pre-aggregate to annual using rucola.preprocessing.compute_annual_totals "
                "or compute_annual_means before passing to Rucola."
            )
            raise ValueError(msg)

    @staticmethod
    def _check_stations(stations: pl.DataFrame) -> None:
        """Raise on duplicate station IDs, null coordinates, or out-of-range coordinates."""
        dupes = stations.group_by("station_id").len().filter(pl.col("len") > 1)["station_id"].to_list()
        if dupes:
            msg = f"`stations` has duplicate station_id(s): {sorted(dupes)}"
            raise ValueError(msg)

        null_coords = stations.filter(pl.col("latitude").is_null() | pl.col("longitude").is_null())[
            "station_id"
        ].to_list()
        if null_coords:
            msg = f"`stations` has null latitude/longitude for station_id(s): {sorted(null_coords)}"
            raise ValueError(msg)

        bad_lat = stations.filter((pl.col("latitude") < _LAT_MIN) | (pl.col("latitude") > _LAT_MAX))[
            "station_id"
        ].to_list()
        if bad_lat:
            msg = f"`stations` has latitude outside [{_LAT_MIN}, {_LAT_MAX}] for station_id(s): {sorted(bad_lat)}"
            raise ValueError(msg)

        bad_lon = stations.filter((pl.col("longitude") < _LON_MIN) | (pl.col("longitude") > _LON_MAX))[
            "station_id"
        ].to_list()
        if bad_lon:
            msg = f"`stations` has longitude outside [{_LON_MIN}, {_LON_MAX}] for station_id(s): {sorted(bad_lon)}"
            raise ValueError(msg)

    @staticmethod
    def _check_station_coverage(values: pl.DataFrame, stations: pl.DataFrame) -> None:
        """All station_ids in values must have a matching entry in stations."""
        value_ids = set(values["station_id"].unique().to_list())
        station_ids = set(stations["station_id"].to_list())
        missing = value_ids - station_ids
        if missing:
            n = len(missing)
            sample = sorted(missing)[:_STATION_ID_SAMPLE_SIZE]
            suffix = " ..." if n > _STATION_ID_SAMPLE_SIZE else ""
            msg = f"{n} station_id(s) in `values` have no entry in `stations`: {sample}{suffix}"
            raise ValueError(msg)

    @classmethod
    def _cast(
        cls,
        values: pl.DataFrame,
        stations: pl.DataFrame | None = None,
        parameter: str | None = None,
    ) -> Self:
        """Normalise column types and construct the instance."""
        _check_columns(values, cls.VALUES_REQUIRED, "values")
        values = values.with_columns(pl.col("station_id").cast(pl.String))
        if stations is not None:
            _check_columns(stations, cls.STATIONS_REQUIRED, "stations")
            stations = stations.with_columns(pl.col("station_id").cast(pl.String))
        return cls(values=values, stations=stations, parameter=parameter)
