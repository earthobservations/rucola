from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import date

    from rucola._algorithms import CorrectionMode, GroupLabel, NeighborInfo
    from rucola._homogeneity import TestResult
    from rucola._normalization import NormalizationConfig
    from rucola._preprocessing import Resolution

# Format of the saved results. Optional keys can be added without a new number.
_SCHEMA_VERSION = 1
_STEP_6, _STEP_6A, _STEP_6B = 6, 61, 62  # a step 6 correction comes from pass 61 or 62


def _package_version() -> str | None:
    try:
        return version("rucola")
    except PackageNotFoundError:  # pragma: no cover  # used from a source tree
        return None


def _plain(value: Any) -> Any:  # noqa: ANN401
    """Return NumPy numbers as Python ones, for JSON; everything else unchanged.

    Nothing is converted to another kind of number, so that recording a setting
    never fails on, or alters, a value that worked in the computation.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    return float(value) if isinstance(value, Real) else value


def _check_schema(d: dict) -> None:
    found = d.get("_version", _SCHEMA_VERSION)
    if found != _SCHEMA_VERSION:
        msg = (
            f"Unsupported result format _version={found!r}; this rucola reads {_SCHEMA_VERSION}. "
            "Load the file with the rucola version that wrote it, or a newer one."
        )
        raise ValueError(msg)


@dataclass
class CorrectionRecord:
    """One correction applied to a station's series.

    ``monthly_factors`` holds the factors (ratio) or offsets (difference) of
    January to December that :meth:`HomogenizationResult.estimate_monthly`
    estimated, and ``None`` otherwise. :meth:`HomogenizationResult.apply_to`
    then uses them for daily and monthly data, and ``factor`` for annual data.
    """

    step: int  # procedure step (1–6) that detected the break; 0 for a manual override
    break_year: int  # first year of the post-break (corrected-to) segment
    factor: float  # multiplied with (ratio) or added to (difference) pre-break values
    monthly_factors: list[float] | None = None

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        d: dict[str, Any] = {"step": self.step, "break_year": self.break_year, "factor": self.factor}
        if self.monthly_factors is not None:
            d["monthly_factors"] = list(self.monthly_factors)
        return d


@dataclass
class StationResult:
    """Full homogenization result for one station.

    ``dropped_by_final_check`` lists the corrections that
    ``RunConfig(final_check=True)`` dropped from the detection, with the factors
    they had before. It is empty without the final check.
    """

    station_id: str
    group: GroupLabel  # final classification, e.g. "H2", "HC3", "HCC6"
    corrections: list[CorrectionRecord]
    neighbors_by_step: dict[int, list[NeighborInfo]]
    annual_original: pl.Series
    annual_corrected: pl.Series
    years: pl.Series
    dropped_by_final_check: list[CorrectionRecord] = field(default_factory=list)

    @property
    def n_corrections(self) -> int:
        return len(self.corrections)

    @property
    def is_homogeneous(self) -> bool:
        return self.group.startswith("H")

    @property
    def break_years(self) -> list[int]:
        return [c.break_year for c in self.corrections]

    __hash__ = None  # mutable dataclass — not hashable

    def __repr__(self) -> str:
        return f"StationResult({self.station_id!r}, group={self.group!r}, corrections={self.n_corrections})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StationResult):
            return NotImplemented
        return (
            self.station_id == other.station_id
            and self.group == other.group
            and self.corrections == other.corrections
            and self.dropped_by_final_check == other.dropped_by_final_check
            and self.neighbors_by_step == other.neighbors_by_step
            and self.annual_original.equals(other.annual_original)
            and self.annual_corrected.equals(other.annual_corrected)
            and self.years.equals(other.years)
        )

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        d = {
            "station_id": self.station_id,
            "group": self.group,
            "corrections": [c.to_dict() for c in self.corrections],
            "neighbors_by_step": {
                str(k): [
                    {
                        "station_id": n.station_id,
                        "distance_km": n.distance_km,
                        "correlation": n.correlation,
                        "weight": n.weight,
                    }
                    for n in v
                ]
                for k, v in self.neighbors_by_step.items()
            },
            "annual_original": self.annual_original.to_list(),
            "annual_corrected": self.annual_corrected.to_list(),
            "years": self.years.to_list(),
        }
        if self.dropped_by_final_check:
            d["dropped_by_final_check"] = [c.to_dict() for c in self.dropped_by_final_check]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> StationResult:
        """Deserialise from a dict produced by to_dict."""
        from rucola._algorithms import NeighborInfo  # noqa: PLC0415

        sid = d["station_id"]
        return cls(
            station_id=sid,
            group=d["group"],
            corrections=[CorrectionRecord(**c) for c in d.get("corrections", [])],
            neighbors_by_step={
                int(k): [NeighborInfo(**n) for n in v] for k, v in d.get("neighbors_by_step", {}).items()
            },
            annual_original=pl.Series(sid, d["annual_original"]),
            annual_corrected=pl.Series(sid, d["annual_corrected"]),
            years=pl.Series("year", d["years"]),
            dropped_by_final_check=[CorrectionRecord(**c) for c in d.get("dropped_by_final_check", [])],
        )


def _reference_stations(result: StationResult) -> list[NeighborInfo]:
    """Return the reference stations as described in ``HomogenizationResult.summary``."""
    tested = result.neighbors_by_step
    if not tested:
        return []
    step = max((c.step for c in result.corrections), default=0)
    if step == _STEP_6:
        step = _STEP_6B if _STEP_6B in tested else _STEP_6A
    return tested.get(step, tested[max(tested)])


@dataclass
class HomogenizationResult:
    """Full 6-step homogenization result for all tested stations.

    ``run_config`` and ``normalization_config`` are the dicts written by
    ``RunConfig.to_dict`` and ``NormalizationConfig.to_dict``.
    ``run_rucola_version`` is the version that ran the detection,
    ``rucola_version`` the one that normalized it. All four are ``None`` for
    results saved by 0.1.0.

    ``mode`` is the correction mode, which :meth:`apply_to` needs; ``None`` for
    results saved by earlier versions.
    """

    station_results: dict[str, StationResult]
    parameter: str
    run_config: dict | None = None
    normalization_config: dict | None = None
    rucola_version: str | None = None
    run_rucola_version: str | None = None
    mode: CorrectionMode | None = None

    def apply_to(
        self,
        values: pl.DataFrame,
        *,
        break_dates: Mapping[str, Mapping[int, date]] | None = None,
        mode: CorrectionMode | None = None,
        resolution: Resolution | None = None,
    ) -> pl.DataFrame:
        """Apply each station's corrections to daily, monthly or annual data.

        Every value dated before a break gets the correction of that break:
        multiplied by the factor (ratio mode) or increased by the offset
        (difference mode). Several corrections of a station add up. By default a
        break in year Y applies to everything before 1 January Y, as for the
        annual series.

        Without :meth:`estimate_monthly` the factors are constant over the year:
        they cannot correct a shift that differs between seasons. With it,
        monthly values get the factor of their month, and daily values a factor
        that changes smoothly from day to day and whose mean over each calendar
        month is the monthly factor; annual values still get ``factor``. Neither
        corrects changes in the daily distribution such as in extremes. In
        difference mode the offset is in the unit of the annual
        series, so it fits daily and monthly data only if the annual values are
        means, not totals. Offsets are not clipped; use ratio mode for
        quantities that cannot be negative.

        Parameters
        ----------
        values :
            Frame with ``station_id``, ``date`` and ``value`` columns, of one
            parameter. ``date`` is read as by :class:`~rucola.Rucola`: a date,
            datetime, ISO date string or integer year; missing dates are
            rejected. NaN counts as missing; infinite values are rejected.
        break_dates :
            Exact break dates from station metadata, as
            ``{station_id: {break_year: date}}``. The date is the first day
            *after* the change: earlier values are corrected. It must lie in the
            year before, of or after the break year, and the breaks of a station
            must stay in order. Integer station_ids are read as strings.
            Breaks without a date keep 1 January. A monthly
            or annual value is corrected as a whole if its ``date`` is before the
            break date.
        mode :
            ``"ratio"`` or ``"difference"``. Only needed for a result that does
            not record its ``mode``, and must not contradict it. For such a
            result, a mode that the annual series show to be wrong raises.
        resolution :
            ``"daily"``, ``"monthly"`` or ``"annual"``. Only matters after
            :meth:`estimate_monthly`. ``None`` (default) detects it per station
            as :func:`~rucola.compute_annual_totals` does, and raises where the
            dates do not settle it: short or irregular series, sub-daily data,
            and one value a year not dated 1 January or 31 December. A series of
            January values only, dated 1 January, looks like annual data: pass
            ``"monthly"`` for it.

        Returns
        -------
        pl.DataFrame
            `values` with the same columns and row order, only ``value``
            corrected: NaN becomes null, and integers become Float64. The input
            should be the data behind the annual series; ``apply_to`` does not
            winsorize or aggregate.

        Warns
        -----
        UserWarning
            If `values` holds stations that are not in the result. They are
            returned unchanged. Also if the ``parameter`` of `values` differs
            from the result's parameter label.

        Raises
        ------
        TypeError
            If `values` is a LazyFrame.
        ValueError
            If the mode is unknown, `break_dates` is invalid, `values` holds
            several parameters, or a manual override has a factor that cannot be
            applied (not finite, or negative in ratio mode). After
            :meth:`estimate_monthly` also if the resolution is unknown or
            contradicts the dates.

        """
        from rucola._apply import apply_corrections  # noqa: PLC0415

        return apply_corrections(self, values, break_dates, mode, resolution)

    def estimate_monthly(self, monthly_values: pl.DataFrame) -> HomogenizationResult:
        """Return a copy of the result whose corrections also have monthly factors.

        Breaks, annual factors and annual series stay as they are. For each
        correction the seasonal cycle of the break is estimated from monthly
        values of the station and of its reference stations, smoothed, and
        shrunk toward no cycle the noisier it is. The factors (ratio) or offsets
        (difference) of January to December are stored in
        :attr:`CorrectionRecord.monthly_factors`, which :meth:`apply_to` uses.

        They agree with the annual correction of each segment between two
        breaks: in difference mode the mean of the 12 offsets is the annual
        offset; in ratio mode the mean of each month in the segment, corrected,
        adds up to what the annual factor gives, so single years differ. A segment
        whose correction stays constant while a later one gets monthly factors
        agrees only approximately (up to about 1 % off).

        Parameters
        ----------
        monthly_values :
            The uncorrected monthly data behind the annual series, as for
            :class:`~rucola.Rucola`: ``station_id``, ``date`` and ``value``, of
            one parameter, of all stations, as the reference stations are needed
            too: monthly totals or means, as they make up the annual series. Its
            yearly means must match the annual values, or in ratio mode also its
            yearly totals.
            Stations that the result does not hold are ignored. Missing months
            are fine.

        Returns
        -------
        HomogenizationResult
            A new result; this one is not changed. Monthly factors that it
            already had are estimated again.

        Warns
        -----
        UserWarning
            Once, if corrections keep their constant factor: no data of the
            station or of any reference station, no recorded reference stations,
            two manual overrides in one year, a factor of 0, or too few values.
            A correction needs 8 calendar months with at least 3 values both
            between it and the break before, and after the station's *last*
            break. If too few values follow the last break, earlier corrections
            are compared with the latest period that has enough, and that one and
            later ones stay constant. Also if corrections
            were estimated without some of the reference stations, for
            example after ``RunConfig(station_ids=...)``. Also if the
            ``parameter`` differs from the result's.

        Raises
        ------
        TypeError
            If `monthly_values` is a LazyFrame.
        ValueError
            If the data are not monthly, hold several parameters, do not fit the
            annual series of a station (for example another unit) or look
            already corrected, or if the result does not record its ``mode``.

        """
        from rucola._monthly import estimate_monthly  # noqa: PLC0415

        return estimate_monthly(self, monthly_values)

    @property
    def corrections(self) -> pl.DataFrame:
        """All applied corrections across all stations, flat DataFrame.

        Columns: station_id, step, break_year, factor, and after
        :meth:`estimate_monthly` also monthly_factors (a list from January to
        December, null where the correction stayed constant).
        """
        records = [
            {
                "station_id": sid,
                "step": c.step,
                "break_year": c.break_year,
                "factor": c.factor,
            }
            for sid, res in self.station_results.items()
            for c in res.corrections
        ]
        if not records:
            return pl.DataFrame(
                schema={
                    "station_id": pl.String,
                    "step": pl.Int32,
                    "break_year": pl.Int32,
                    "factor": pl.Float64,
                },
            )
        frame = pl.DataFrame(records)
        monthly = [c.monthly_factors for res in self.station_results.values() for c in res.corrections]
        if any(m is not None for m in monthly):
            frame = frame.with_columns(pl.Series("monthly_factors", monthly, dtype=pl.List(pl.Float64)))
        return frame.sort("station_id", "step", "break_year")

    @property
    def summary(self) -> pl.DataFrame:
        """One row per tested station.

        Sorted by n_corrections descending. Columns: station_id, group,
        n_corrections, break_years, n_neighbors. ``n_neighbors`` counts the
        reference stations of the step behind the last applied correction (for
        step 6, those of pass 6b). Without such a step (no correction, or only
        overrides) it is that of the last step that tested the station.
        """
        records = [
            {
                "station_id": sid,
                "group": res.group,
                "n_corrections": res.n_corrections,
                "break_years": res.break_years,
                "n_neighbors": len(_reference_stations(res)),
            }
            for sid, res in self.station_results.items()
        ]
        if not records:
            return pl.DataFrame(
                schema={
                    "station_id": pl.String,
                    "group": pl.String,
                    "n_corrections": pl.Int32,
                    "break_years": pl.List(pl.Int32),
                    "n_neighbors": pl.Int32,
                },
            )
        return pl.DataFrame(records).sort("n_corrections", "station_id", descending=[True, False])

    @property
    def group_counts(self) -> pl.DataFrame:
        """Count of stations per final group label."""
        return self.summary.group_by("group").len().rename({"len": "n_stations"}).sort("group")

    def __repr__(self) -> str:
        n = len(self.station_results)
        n_h = sum(1 for r in self.station_results.values() if r.is_homogeneous)
        n_corr = sum(r.n_corrections for r in self.station_results.values())
        return (
            f"HomogenizationResult("
            f"parameter={self.parameter!r}, "
            f"{n} stations: {n_h} homogeneous, "
            f"{n - n_h} not homogeneous, "
            f"{n_corr} total corrections)"
        )

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        return {
            "_version": _SCHEMA_VERSION,
            "parameter": self.parameter,
            "station_results": {sid: sr.to_dict() for sid, sr in self.station_results.items()},
            "run_config": self.run_config,
            "normalization_config": self.normalization_config,
            "rucola_version": self.rucola_version,
            "run_rucola_version": self.run_rucola_version,
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, d: dict) -> HomogenizationResult:
        """Deserialise from a dict produced by to_dict."""
        _check_schema(d)
        return cls(
            parameter=d["parameter"],
            station_results={sid: StationResult.from_dict(sr) for sid, sr in d["station_results"].items()},
            run_config=d.get("run_config"),
            normalization_config=d.get("normalization_config"),
            rucola_version=d.get("rucola_version"),
            run_rucola_version=d.get("run_rucola_version"),
            mode=d.get("mode"),
        )

    def to_json(self, path: str | Path) -> None:
        """Write to a JSON file at path."""
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def from_json(cls, path: str | Path) -> HomogenizationResult:
        """Load from a JSON file written by to_json."""
        return cls.from_dict(json.loads(Path(path).read_text()))


# ── Detection-phase result types ─────────────────────────────────────────────


@dataclass
class DetectionRecord:
    """All test results for one station at one procedure step.

    ``final_check`` says what ``RunConfig(final_check=True)`` did with the
    correction of this step: ``"kept"``, with ``factor`` and ``q_series`` those
    of the final check, or ``"dropped"``. Otherwise it is ``None``.
    """

    step: int
    break_year: int | None
    factor: float
    test_results: list[TestResult] = field(default_factory=list)
    was_applied: bool = False
    # Q-series the factor was estimated from, one value per year of the station.
    # Only stored for applied breaks; None for results saved by 0.1.0.
    q_series: list[float | None] | None = None
    final_check: Literal["kept", "dropped"] | None = None

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        d: dict[str, Any] = {
            "step": self.step,
            "break_year": self.break_year,
            "factor": self.factor,
            "test_results": [r.to_dict() for r in self.test_results],
            "was_applied": self.was_applied,
            "q_series": self.q_series,
        }
        if self.final_check is not None:
            d["final_check"] = self.final_check
        return d

    @classmethod
    def from_dict(cls, d: dict) -> DetectionRecord:
        """Deserialise from a dict produced by to_dict."""
        from rucola._homogeneity import TestResult  # noqa: PLC0415

        return cls(
            step=d["step"],
            break_year=d["break_year"],
            factor=d["factor"],
            test_results=[TestResult.from_dict(r) for r in d.get("test_results", [])],
            was_applied=d.get("was_applied", False),
            q_series=d.get("q_series"),
            final_check=d.get("final_check"),
        )


@dataclass
class StationDetection:
    """Raw detection data for one station across all procedure steps."""

    station_id: str
    group: GroupLabel
    annual_original: pl.Series
    annual_corrected: pl.Series
    years: pl.Series
    detections_by_step: dict[int, DetectionRecord] = field(default_factory=dict)
    neighbors_by_step: dict[int, list[NeighborInfo]] = field(default_factory=dict)
    corrections: list[CorrectionRecord] = field(default_factory=list)

    __hash__ = None  # mutable dataclass — not hashable

    def __repr__(self) -> str:
        n_years = self.annual_original.drop_nulls().len()
        steps = sorted(self.neighbors_by_step)
        return (
            f"StationDetection({self.station_id!r}, group={self.group!r}, "
            f"years={n_years}, corrections={len(self.corrections)}, steps_tested={steps})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StationDetection):
            return NotImplemented
        return (
            self.station_id == other.station_id
            and self.group == other.group
            and self.detections_by_step == other.detections_by_step
            and self.corrections == other.corrections
            and self.annual_original.equals(other.annual_original)
            and self.annual_corrected.equals(other.annual_corrected)
            and self.years.equals(other.years)
        )

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        return {
            "station_id": self.station_id,
            "group": self.group,
            "annual_original": self.annual_original.to_list(),
            "annual_corrected": self.annual_corrected.to_list(),
            "years": self.years.to_list(),
            "detections_by_step": {str(k): v.to_dict() for k, v in self.detections_by_step.items()},
            "neighbors_by_step": {
                str(k): [
                    {
                        "station_id": n.station_id,
                        "distance_km": n.distance_km,
                        "correlation": n.correlation,
                        "weight": n.weight,
                    }
                    for n in v
                ]
                for k, v in self.neighbors_by_step.items()
            },
            "corrections": [c.to_dict() for c in self.corrections],
        }

    @classmethod
    def from_dict(cls, d: dict) -> StationDetection:
        """Deserialise from a dict produced by to_dict."""
        from rucola._algorithms import NeighborInfo  # noqa: PLC0415

        return cls(
            station_id=d["station_id"],
            group=d["group"],
            annual_original=pl.Series(d["station_id"], d["annual_original"]),
            annual_corrected=pl.Series(d["station_id"], d["annual_corrected"]),
            years=pl.Series("year", d["years"]),
            detections_by_step={
                int(k): DetectionRecord.from_dict(v) for k, v in d.get("detections_by_step", {}).items()
            },
            neighbors_by_step={
                int(k): [NeighborInfo(**n) for n in v] for k, v in d.get("neighbors_by_step", {}).items()
            },
            corrections=[CorrectionRecord(**c) for c in d.get("corrections", [])],
        )


@dataclass
class DetectionResult:
    """Raw output of Rucola.run() — all test results before normalization.

    ``run_config`` is the dict written by ``RunConfig.to_dict`` and
    ``rucola_version`` the version that ran; both are ``None`` for results
    saved by 0.1.0.
    """

    station_detections: dict[str, StationDetection]
    parameter: str
    mode: CorrectionMode = "ratio"
    run_config: dict | None = None
    rucola_version: str | None = None

    def normalize(self, config: NormalizationConfig | None = None) -> HomogenizationResult:
        """Apply corrections based on config and return a HomogenizationResult.

        Parameters
        ----------
        config :
            Normalization configuration. Defaults to NormalizationConfig() if not provided.

        """
        from rucola._normalization import NormalizationConfig as _Cfg  # noqa: PLC0415
        from rucola._normalization import Normalizer  # noqa: PLC0415

        return Normalizer(config or _Cfg()).apply(self)

    @property
    def summary(self) -> pl.DataFrame:
        """Per-station detection summary.

        Columns: station_id, group, n_steps_tested, n_significant, n_applied.
        Sorted by n_significant descending.
        """
        records = []
        for sid, det in self.station_detections.items():
            n_significant = sum(
                1 for rec in det.detections_by_step.values() for tr in rec.test_results if tr.is_significant
            )
            records.append(
                {
                    "station_id": sid,
                    "group": det.group,
                    "n_steps_tested": len(det.detections_by_step),
                    "n_significant": n_significant,
                    "n_applied": len(det.corrections),
                }
            )
        if not records:
            return pl.DataFrame(
                schema={
                    "station_id": pl.String,
                    "group": pl.String,
                    "n_steps_tested": pl.Int32,
                    "n_significant": pl.Int32,
                    "n_applied": pl.Int32,
                }
            )
        return pl.DataFrame(records).sort("n_significant", "station_id", descending=[True, False])

    def to_markdown(self) -> str:  # noqa: C901
        """Render detection results as a Markdown document.

        Produces a summary table followed by a per-station section. Each
        station section contains a step overview and — when multiple tests are
        run or tests disagree on the break year — a per-step detail table
        showing each test's result individually.
        """

        def _step_label(step: int) -> str:
            return {61: "6a", 62: "6b", 63: "6c"}.get(step, str(step))

        def _row(*cells: str) -> str:
            return "| " + " | ".join(cells) + " |"

        lines: list[str] = [
            f"# Detection Results — {self.parameter}",
            "",
            "## Summary",
            "",
            _row("station_id", "group", "steps_tested", "n_significant", "breaks_applied"),
            _row(*["---"] * 5),
        ]

        ordered = sorted(
            self.station_detections.items(),
            key=lambda x: len(x[1].corrections),
            reverse=True,
        )

        for sid, det in ordered:
            n_sig = sum(1 for rec in det.detections_by_step.values() for tr in rec.test_results if tr.is_significant)
            lines.append(
                _row(
                    sid,
                    det.group or "—",
                    str(len(det.detections_by_step)),
                    str(n_sig),
                    str(len(det.corrections)),
                )
            )

        lines += ["", "---", ""]

        for sid, det in ordered:
            if not det.detections_by_step:
                continue

            lines.append(f"## {sid}  ·  {det.group or '—'}")
            lines.append("")
            lines += [
                _row("step", "break_year", "applied"),
                _row(*["---"] * 3),
            ]
            for step, rec in sorted(det.detections_by_step.items()):
                year_str = "—" if rec.break_year is None else str(rec.break_year)
                applied = "yes" if rec.was_applied else "no"
                lines.append(_row(_step_label(step), year_str, "dropped" if rec.final_check == "dropped" else applied))
            lines.append("")

            for step, rec in sorted(det.detections_by_step.items()):
                if not rec.test_results:
                    continue

                break_years = {tr.break_year for tr in rec.test_results if tr.is_significant}
                status = "applied" if rec.was_applied else "not applied"
                if rec.final_check == "dropped":
                    status = "dropped by the final check"
                heading = f"### Step {_step_label(step)} · {status}"
                if len(break_years) > 1:
                    heading += f" · ⚠ year disagreement {sorted(break_years)}"
                lines += [heading, ""]
                lines += [
                    _row("test", "significant", "break_year", "relative_signal"),
                    _row(*["---"] * 4),
                ]
                for tr in rec.test_results:
                    sig = "**yes**" if tr.is_significant else "no"
                    lines.append(_row(tr.test_name, sig, str(tr.break_year), f"{tr.relative_signal:.3f}"))
                lines.append("")

        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        return {
            "_version": _SCHEMA_VERSION,
            "parameter": self.parameter,
            "mode": self.mode,
            "station_detections": {sid: sd.to_dict() for sid, sd in self.station_detections.items()},
            "run_config": self.run_config,
            "rucola_version": self.rucola_version,
        }

    def to_json(self, path: str | Path) -> None:
        """Write to a JSON file at path."""
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def from_dict(cls, d: dict) -> DetectionResult:
        """Deserialise from a dict produced by to_dict."""
        _check_schema(d)
        return cls(
            parameter=d["parameter"],
            mode=d.get("mode", "ratio"),
            station_detections={sid: StationDetection.from_dict(sd) for sid, sd in d["station_detections"].items()},
            run_config=d.get("run_config"),
            rucola_version=d.get("rucola_version"),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> DetectionResult:
        """Load from a JSON file written by to_json."""
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:
        """Return short summary string."""
        n = len(self.station_detections)
        total = sum(len(sd.corrections) for sd in self.station_detections.values())
        return f"DetectionResult(parameter={self.parameter!r}, stations={n}, corrections_applied={total})"
