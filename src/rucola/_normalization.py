"""Normalization config, break predicates, and correction logic."""

from __future__ import annotations

import json
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, ClassVar, Literal, TypeVar

import polars as pl

from rucola._algorithms import CorrectionMode, apply_correction, compute_correction_factor
from rucola._results import (
    CorrectionRecord,
    DetectionRecord,
    HomogenizationResult,
    StationResult,
    _package_version,
    _plain,
)
from rucola._significance import strength

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Set as AbstractSet

    from rucola._algorithms import GroupLabel
    from rucola._homogeneity import TestResult
    from rucola._results import DetectionResult, StationDetection

ConsensusRule = Literal["unanimous", "majority", "any", "strongest_signal"]
Tiebreak = Literal["strongest_signal", "skip"]

_STEP_6C_DIAGNOSTIC = 63  # post-correction re-test; never applied as a correction
_STEP_6_PASSES = (61, 62)  # recorded as step 6 in corrections
_STEP_5 = 5  # only the stations corrected at step 4 are tested there

# Label of a corrected station when some of the breaks run() corrected are left in
_INCOMPLETE_GROUPS: dict[GroupLabel, GroupLabel] = {
    "H1": "IC4",
    "H2": "IC3",
    "HC3": "IC3",
    "H4": "IC4",
    "HC4": "IC4",
    "HC5": "IC5",
    "HCC6": "ICC6",
}


def _recorded_step(step: int) -> int:
    """Return the step of a correction: both passes of step 6 are step 6."""
    return 6 if step in _STEP_6_PASSES else step


# ---------------------------------------------------------------------------
# BreakInfo — context passed to predicates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BreakInfo:
    """Context passed to a :class:`BreakPredicate` for each candidate correction.

    Parameters
    ----------
    station_id :
        The station being evaluated.
    break_year :
        Year the correction would be applied at: the year ``run()`` used, unless
        the filters leave no test supporting it.
    factor :
        Correction factor (ratio: multiplicative; difference: additive). It is
        re-estimated if an earlier correction of the station was rejected.
    step :
        Procedure step at which this break was detected: 1, 2, 4, 5, or 61 / 62
        for the two passes of step 6.
    mode :
        Correction mode — ``"ratio"`` or ``"difference"``.
    test_results :
        Individual results from each homogeneity test, including each
        test's suggested break year and test statistic.
    n_neighbors :
        Number of reference stations used to build the reference series at
        this step. Used by :class:`NeighborCountAbove`.

    """

    station_id: str
    break_year: int
    factor: float
    step: int
    mode: CorrectionMode
    test_results: list[TestResult]
    n_neighbors: int = 0


# ---------------------------------------------------------------------------
# Predicate base and registry
# ---------------------------------------------------------------------------

_PRED_REGISTRY: dict[str, type[BreakPredicate]] = {}

_PredT = TypeVar("_PredT", bound="BreakPredicate")


def _register(name: str) -> Callable[[type[_PredT]], type[_PredT]]:
    def _decorator(cls: type[_PredT]) -> type[_PredT]:
        _PRED_REGISTRY[name] = cls
        cls._pred_type = name
        return cls

    return _decorator


class BreakPredicate(ABC):
    """Abstract base for composable, serializable break predicates.

    Combine predicates with ``&`` (AND), ``|`` (OR), and ``~`` (NOT):

    >>> from rucola import YearBetween, StationIn
    >>> p = YearBetween(min=1960, max=2010) & StationIn({"S1", "S3"})
    >>> p2 = YearBetween(min=1950, max=1960) | YearBetween(min=2000, max=2010)
    >>> p3 = ~StationIn({"S2"})

    """

    _pred_type: ClassVar[str] = ""

    @abstractmethod
    def __call__(self, info: BreakInfo) -> bool:
        """Return True to accept the break, False to discard it."""

    def __and__(self, other: BreakPredicate) -> BreakPredicate:
        return _AndPredicate(self, other)

    def __or__(self, other: BreakPredicate) -> BreakPredicate:
        return _OrPredicate(self, other)

    def __invert__(self) -> BreakPredicate:
        return _NotPredicate(self)

    @abstractmethod
    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""

    @classmethod
    def from_dict(cls, d: dict) -> BreakPredicate:
        """Deserialise from a dict produced by to_dict."""
        pred_type = d["type"]
        if pred_type not in _PRED_REGISTRY:
            msg = f"Unknown predicate type {pred_type!r}. Known: {sorted(_PRED_REGISTRY)}"
            raise ValueError(msg)
        return _PRED_REGISTRY[pred_type]._from_dict(d)  # type: ignore[attr-defined]  # noqa: SLF001

    @classmethod
    def _from_dict(cls, d: dict) -> BreakPredicate:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Leaf predicates
# ---------------------------------------------------------------------------


@_register("year_between")
@dataclass(frozen=True)
class YearBetween(BreakPredicate):
    """Accept breaks whose year falls within [min, max] (inclusive, both optional).

    Parameters
    ----------
    min :
        Earliest acceptable break year.
    max :
        Latest acceptable break year.

    """

    min: int | None = None
    max: int | None = None

    def __call__(self, info: BreakInfo) -> bool:
        if self.min is not None and info.break_year < self.min:
            return False
        return self.max is None or info.break_year <= self.max

    def to_dict(self) -> dict:
        return {"type": "year_between", "min": self.min, "max": self.max}

    @classmethod
    def _from_dict(cls, d: dict) -> YearBetween:
        return cls(min=d.get("min"), max=d.get("max"))


@_register("station_in")
@dataclass(frozen=True)
class StationIn(BreakPredicate):
    """Accept breaks only for stations in the given set.

    Parameters
    ----------
    station_ids :
        Whitelist of station IDs to correct. All others are left uncorrected.

    """

    station_ids: AbstractSet[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.station_ids, frozenset):
            object.__setattr__(self, "station_ids", frozenset(self.station_ids))

    def __call__(self, info: BreakInfo) -> bool:
        return info.station_id in self.station_ids

    def to_dict(self) -> dict:
        return {"type": "station_in", "station_ids": sorted(self.station_ids)}

    @classmethod
    def _from_dict(cls, d: dict) -> StationIn:
        return cls(station_ids=frozenset(d["station_ids"]))


@_register("step_in")
@dataclass(frozen=True)
class StepIn(BreakPredicate):
    """Accept breaks detected in specific procedure steps.

    Parameters
    ----------
    steps :
        Set of step numbers to accept: 2, 4, and 61 / 62 for the two passes
        (6a / 6b) of step 6. ``6`` matches nothing. Neither do ``1``, ``3`` and
        ``5``, because these steps do not correct the series.

    """

    steps: AbstractSet[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.steps, frozenset):
            object.__setattr__(self, "steps", frozenset(self.steps))

    def __call__(self, info: BreakInfo) -> bool:
        return info.step in self.steps

    def to_dict(self) -> dict:
        return {"type": "step_in", "steps": sorted(self.steps)}

    @classmethod
    def _from_dict(cls, d: dict) -> StepIn:
        return cls(steps=frozenset(d["steps"]))


@_register("test_significant")
@dataclass(frozen=True)
class TestSignificant(BreakPredicate):
    """Accept breaks where a specific test flagged the series as significant.

    Parameters
    ----------
    test_name :
        Test name to require (e.g. ``"snht"``, ``"buishand"``, ``"pettitt"``).

    """

    test_name: str = ""

    def __call__(self, info: BreakInfo) -> bool:
        return any(tr.test_name == self.test_name and tr.is_significant for tr in info.test_results)

    def to_dict(self) -> dict:
        return {"type": "test_significant", "test_name": self.test_name}

    @classmethod
    def _from_dict(cls, d: dict) -> TestSignificant:
        return cls(test_name=d["test_name"])


@_register("magnitude_above")
@dataclass(frozen=True)
class MagnitudeAbove(BreakPredicate):
    """Accept breaks whose correction magnitude exceeds a threshold.

    Magnitude is ``|factor - 1|`` in ratio mode and ``|factor|`` in difference mode.

    Parameters
    ----------
    threshold :
        Absolute correction magnitude a break must exceed. The comparison is
        strict: a magnitude equal to the threshold is rejected.

    """

    threshold: float = 0.0

    def __call__(self, info: BreakInfo) -> bool:
        magnitude = abs(info.factor - 1.0) if info.mode == "ratio" else abs(info.factor)
        return magnitude > self.threshold

    def to_dict(self) -> dict:
        return {"type": "magnitude_above", "threshold": self.threshold}

    @classmethod
    def _from_dict(cls, d: dict) -> MagnitudeAbove:
        return cls(threshold=d["threshold"])


@_register("signal_above")
@dataclass(frozen=True)
class SignalAbove(BreakPredicate):
    """Accept breaks where the maximum relative signal exceeds a threshold.

    Relative signal is ``test_statistic / critical_value``; values above 1.0
    are significant. Use this to require a stronger signal than the test's own
    95 % threshold without changing the critical value.

    Parameters
    ----------
    threshold :
        Relative signal that at least one test result must exceed. The comparison
        is strict: a signal equal to the threshold is rejected.

    """

    threshold: float = 1.0

    def __call__(self, info: BreakInfo) -> bool:
        if not info.test_results:
            return False
        return max(tr.relative_signal for tr in info.test_results) > self.threshold

    def to_dict(self) -> dict:
        return {"type": "signal_above", "threshold": self.threshold}

    @classmethod
    def _from_dict(cls, d: dict) -> SignalAbove:
        return cls(threshold=d["threshold"])


@_register("n_significant_above")
@dataclass(frozen=True)
class NSignificantAbove(BreakPredicate):
    """Accept breaks where at least ``n`` tests are significant.

    The bound is inclusive (``>= n``), unlike :class:`MagnitudeAbove` and
    :class:`SignalAbove`, which are strict.

    Provides finer control than the ``consensus`` rule on
    :class:`NormalizationConfig`, which uses relative thresholds
    (any / majority / unanimous). Use this when you want an absolute count
    independent of how many tests were run.

    Parameters
    ----------
    n :
        Minimum number of significant tests required.

    """

    n: int = 1

    def __call__(self, info: BreakInfo) -> bool:
        return sum(1 for tr in info.test_results if tr.is_significant) >= self.n

    def to_dict(self) -> dict:
        return {"type": "n_significant_above", "n": self.n}

    @classmethod
    def _from_dict(cls, d: dict) -> NSignificantAbove:
        return cls(n=d["n"])


@_register("neighbor_count_above")
@dataclass(frozen=True)
class NeighborCountAbove(BreakPredicate):
    """Accept breaks detected using at least ``n`` reference stations.

    Breaks built from very few neighbors are less reliable. This predicate
    lets you discard detections that lacked a solid reference pool.

    The bound is inclusive (``>= n``), unlike :class:`MagnitudeAbove` and
    :class:`SignalAbove`, which are strict.

    With ``RunConfig(target_neighbors_per_year=...)`` above 0, a reference can
    have more than ``max_neighbors`` stations, some of which cover only a few
    years. ``n`` counts all of them, so it says less about how many have data in
    any one year.

    Parameters
    ----------
    n :
        Minimum number of neighbors required.

    """

    n: int = 1

    def __call__(self, info: BreakInfo) -> bool:
        return info.n_neighbors >= self.n

    def to_dict(self) -> dict:
        return {"type": "neighbor_count_above", "n": self.n}

    @classmethod
    def _from_dict(cls, d: dict) -> NeighborCountAbove:
        return cls(n=d["n"])


# ---------------------------------------------------------------------------
# Composite predicates
# ---------------------------------------------------------------------------


@_register("and")
@dataclass(frozen=True)
class _AndPredicate(BreakPredicate):
    left: BreakPredicate
    right: BreakPredicate

    def __call__(self, info: BreakInfo) -> bool:
        return self.left(info) and self.right(info)

    def to_dict(self) -> dict:
        return {"type": "and", "left": self.left.to_dict(), "right": self.right.to_dict()}

    @classmethod
    def _from_dict(cls, d: dict) -> _AndPredicate:
        return cls(
            left=BreakPredicate.from_dict(d["left"]),
            right=BreakPredicate.from_dict(d["right"]),
        )


@_register("or")
@dataclass(frozen=True)
class _OrPredicate(BreakPredicate):
    left: BreakPredicate
    right: BreakPredicate

    def __call__(self, info: BreakInfo) -> bool:
        return self.left(info) or self.right(info)

    def to_dict(self) -> dict:
        return {"type": "or", "left": self.left.to_dict(), "right": self.right.to_dict()}

    @classmethod
    def _from_dict(cls, d: dict) -> _OrPredicate:
        return cls(
            left=BreakPredicate.from_dict(d["left"]),
            right=BreakPredicate.from_dict(d["right"]),
        )


@_register("not")
@dataclass(frozen=True)
class _NotPredicate(BreakPredicate):
    operand: BreakPredicate

    def __call__(self, info: BreakInfo) -> bool:
        return not self.operand(info)

    def to_dict(self) -> dict:
        return {"type": "not", "operand": self.operand.to_dict()}

    @classmethod
    def _from_dict(cls, d: dict) -> _NotPredicate:
        return cls(operand=BreakPredicate.from_dict(d["operand"]))


def _edge_safe(tr: TestResult, min_years: int) -> bool:
    """Return True if break_year is at least min_years from either segment boundary."""
    return tr.break_year - tr.segment_start >= min_years and tr.segment_end - tr.break_year + 1 >= min_years


def supported_values(
    q_series: pl.Series, years: pl.Series, test_results: list[TestResult], break_year: int
) -> pl.Series:
    """Return *q_series* limited to the values behind the break, for estimating its factor.

    A test may have left out values at an end to find a break
    (:meth:`HomogenizationTest.detect_past_edges`), so they must not enter the
    step size either. Values outside the segment of any significant result are
    set to null, also if that test puts the break in another year: what one test
    left out stays out, even if another one tested the whole series. A result
    whose segment has no value before the break, or none from it on, is ignored,
    so the order of the results does not matter. It depends only on what a
    detection stores, so ``run()`` and ``normalize()`` select the same values.
    """
    rows = list(zip(q_series.to_list(), years.to_list(), strict=True))
    # compute_correction_factor needs a value on both sides. Segments that each have
    # one share the values next to the break, so their intersection has one too
    usable = [
        r
        for r in test_results
        if r.is_significant
        and {y >= break_year for v, y in rows if v is not None and r.segment_start <= y <= r.segment_end}
        == {False, True}
    ]
    if not usable:
        return q_series
    first = max(r.segment_start for r in usable)
    last = min(r.segment_end for r in usable)
    return pl.Series(q_series.name, [v if first <= y <= last else None for v, y in rows], dtype=pl.Float64)


def swap_corrections(
    q_series: pl.Series,
    years: pl.Series,
    old: list[tuple[int, float]],
    new: list[tuple[int, float]],
    mode: CorrectionMode,
) -> pl.Series:
    """Return *q_series* with the corrections *old* taken out and *new* put in, each a (break_year, factor)."""
    q = []
    for value, y in zip(q_series.to_list(), years.to_list(), strict=True):
        v = value
        if v is not None:
            for pairs, sign in ((old, -1), (new, 1)):
                for break_year, f in pairs:
                    if y < break_year:
                        v = v * f**sign if mode == "ratio" else v + sign * f
        q.append(v)
    return pl.Series(q_series.name, q, dtype=pl.Float64)


# ---------------------------------------------------------------------------
# NormalizationConfig
# ---------------------------------------------------------------------------


@dataclass
class NormalizationConfig:
    """Configuration for how detections are turned into corrections.

    Parameters
    ----------
    consensus :
        How many tests must agree to accept a break.
        ``"unanimous"`` — all tests; ``"majority"`` — more than half;
        With the default ``tiebreak="strongest_signal"`` these two and
        ``"any"`` give the same result: one passing test is enough. They differ
        only with ``tiebreak="skip"``.
        ``"any"`` — at least one; ``"strongest_signal"`` — always use
        the test with the highest relative signal, ignoring the others.
    break_window_years :
        Tolerance (±years) within which two tests are considered to agree
        on the same break year.
    tiebreak :
        What to do when no consensus is reached.
        ``"strongest_signal"`` — use the detection with the highest
        relative signal; ``"skip"`` — do not correct this station/step.
    min_correction_magnitude :
        Ignore corrections below this absolute magnitude
        (ratio: |factor − 1|; difference: |factor|).
    min_relative_signal :
        Minimum ratio of test statistic to critical value required to accept
        a break (default: 1.0). Should match the value used on the
        :class:`HomogenizationTest` instances during detection.
    max_corrections_per_station :
        Cap on the number of detected breaks applied per station. ``None``
        (default) applies all that pass the filters, as ``run()`` does. With a
        cap, the breaks with the strongest evidence are kept (smallest p-value,
        see :func:`~rucola.p_value`) and their factors are re-estimated without
        the others. ``overrides`` are not capped.
    predicate :
        Optional :class:`BreakPredicate` (or composed predicate) to filter
        which detected breaks are accepted. Fully serializable.

        Example::

            from rucola import YearBetween, StationIn
            NormalizationConfig(
                predicate=YearBetween(min=1960, max=2010) & ~StationIn({"S2"})
            )

    min_years_from_end :
        Breaks detected within this many years of either series boundary are
        rejected as edge-effect artefacts (Hawkins 1977). Must match the value
        used by the homogeneity tests during detection (default: 5).
    overrides :
        Per-station manual corrections that *replace* the algorithmically
        detected breaks entirely. Dict mapping station_id to a list of
        ``(break_year, factor)`` tuples. Every override is applied: they skip
        all filters and the cap. A station ID that is not in the result raises a
        warning.

    """

    consensus: ConsensusRule = "majority"
    break_window_years: int = 2
    tiebreak: Tiebreak = "strongest_signal"
    min_correction_magnitude: float = 0.0
    min_relative_signal: float = 1.0
    max_corrections_per_station: int | None = None
    min_years_from_end: int = 5
    predicate: BreakPredicate | None = None
    overrides: dict[str, list[tuple[int, float]]] | None = None

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        d = {f.name: _plain(getattr(self, f.name)) for f in fields(self) if f.name not in ("predicate", "overrides")}
        d["predicate"] = None if self.predicate is None else self.predicate.to_dict()
        d["overrides"] = (
            None
            if self.overrides is None
            else {sid: [[_plain(y), _plain(f)] for y, f in pairs] for sid, pairs in self.overrides.items()}
        )
        return d

    @classmethod
    def from_dict(cls, d: dict) -> NormalizationConfig:
        """Deserialise from a dict produced by to_dict. Missing keys keep their default."""
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            msg = f"Unknown NormalizationConfig key(s): {unknown}"
            raise ValueError(msg)
        kwargs = dict(d)
        if kwargs.get("predicate") is not None:
            kwargs["predicate"] = BreakPredicate.from_dict(kwargs["predicate"])
        if kwargs.get("overrides") is not None:
            kwargs["overrides"] = {sid: [(y, f) for y, f in pairs] for sid, pairs in kwargs["overrides"].items()}
        return cls(**kwargs)


def _recorded(config: NormalizationConfig) -> dict | None:
    """Return the config as stored with a result, or None if it cannot be written to JSON."""
    try:
        d = config.to_dict()
        json.dumps(d)
    except (TypeError, ValueError, NotImplementedError):
        warnings.warn("NormalizationConfig is not serialisable and is not stored with the result.", stacklevel=4)
        return None
    return d


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------


class Normalizer:
    """Re-applies detected corrections to the original annual series.

    Only breaks that ``run()`` corrected can be applied. They are applied in the
    order of the steps, each factor being relative to the series with the
    earlier corrections. If one of those is rejected, the later factors are
    estimated again from the Q-series stored in the detection, against the same
    reference series.

    After ``RunConfig(final_check=True)`` each factor is relative to the series
    with all other corrections of the station, so all of them are re-estimated if
    one is rejected. The final check itself is not repeated.
    """

    def __init__(self, config: NormalizationConfig) -> None:
        """Initialise with a NormalizationConfig."""
        self._cfg = config

    def apply(self, result: DetectionResult) -> HomogenizationResult:
        """Apply corrections from result according to config and return HomogenizationResult."""
        cap = self._cfg.max_corrections_per_station
        if cap is not None and cap < 0:
            msg = f"max_corrections_per_station must be None or >= 0, got {cap!r}."
            raise ValueError(msg)
        mode = result.mode
        overrides = self._cfg.overrides or {}
        unknown = sorted(set(overrides) - set(result.station_detections))
        if unknown:
            warnings.warn(f"overrides for station(s) not in the result are ignored: {unknown}", stacklevel=3)

        station_results: dict[str, StationResult] = {}
        for sid, det in result.station_detections.items():
            if sid in overrides:
                # step 0: set by hand, not detected
                corrections = [CorrectionRecord(step=0, break_year=y, factor=f) for y, f in overrides[sid]]
            else:
                corrections = self._select(det, mode)

            # In the order of the steps, so that the values are exactly those of run()
            annual = det.annual_original
            for c in corrections:
                annual = apply_correction(annual, det.years, c.break_year, c.factor, mode)

            station_results[sid] = StationResult(
                station_id=sid,
                group=self._group(det, corrections, overridden=sid in overrides),
                corrections=sorted(corrections, key=lambda c: c.break_year),
                neighbors_by_step=det.neighbors_by_step,
                annual_original=det.annual_original,
                annual_corrected=annual,
                years=det.years,
                dropped_by_final_check=[
                    CorrectionRecord(step=_recorded_step(step), break_year=rec.break_year, factor=rec.factor)
                    for step, rec in sorted(det.detections_by_step.items())
                    if rec.final_check == "dropped" and rec.break_year is not None
                ],
            )

        return HomogenizationResult(
            station_results=station_results,
            parameter=result.parameter,
            run_config=result.run_config,
            normalization_config=_recorded(self._cfg),
            rucola_version=_package_version(),
            run_rucola_version=result.rucola_version,
            mode=mode,
        )

    @staticmethod
    def _group(det: StationDetection, corrections: list[CorrectionRecord], *, overridden: bool) -> GroupLabel:
        """Return the label that holds for the series with these corrections."""
        applied = sorted((c.break_year, c.factor) for c in corrections)
        if applied == sorted((c.break_year, c.factor) for c in det.corrections):
            # Results saved by 0.1.0 label some corrected stations as never corrected
            return "HC4" if applied and det.group in ("H1", "H2", "H4") else det.group
        if overridden:
            return "UNVERIFIED"
        if det.group in ("UNTESTABLE", "INSUFFICIENT_DATA"):
            return det.group
        if not {(c.step, c.break_year) for c in corrections} <= {(c.step, c.break_year) for c in det.corrections}:
            return "UNVERIFIED"  # a break moved to a year that run() did not test
        if det.group in ("HCC6", "ICC6") and len(corrections) == 1:
            # One correction left, so the label run() would give a station with one
            return "IC5" if _STEP_5 in det.detections_by_step else "IC4"
        return _INCOMPLETE_GROUPS.get(det.group, det.group) if applied else "I4"

    def _select(self, det: StationDetection, mode: CorrectionMode) -> list[CorrectionRecord]:
        """Return the detected corrections that pass the filters and the cap, in step order."""
        detected = {
            step: rec
            for step, rec in sorted(det.detections_by_step.items())
            if step != _STEP_6C_DIAGNOSTIC and rec.was_applied and rec.break_year is not None
        }
        allowed = list(detected)
        cap = self._cfg.max_corrections_per_station
        checked = any(rec.final_check == "kept" for rec in detected.values())
        replay = self._replay_checked if checked else self._replay
        while True:
            applied = replay(det, detected, allowed, mode)
            if cap is None or len(applied) <= cap:
                break
            # Keep the strongest; the factors depend on each other, so start over
            ranked = sorted(applied, key=lambda s: self._evidence(detected[s], applied[s][0]), reverse=True)
            allowed = sorted(ranked[:cap])
        return [
            CorrectionRecord(step=_recorded_step(step), break_year=year, factor=factor)
            for step, (year, factor) in applied.items()
        ]

    def _replay(
        self,
        det: StationDetection,
        detected: dict[int, DetectionRecord],
        allowed: list[int],
        mode: CorrectionMode,
    ) -> dict[int, tuple[int, float]]:
        """Apply the filters step by step and return {step: (break_year, factor)}."""
        applied: dict[int, tuple[int, float]] = {}
        for step in allowed:
            rec = detected[step]
            year = self._resolve(rec)
            if year is None:  # rejected
                continue
            in_run = [(r.break_year, r.factor) for s, r in detected.items() if s < step and r.break_year is not None]
            factor = self._factor(det, rec, year, in_run, list(applied.values()), mode)
            if self._accepts(det, rec, step, year, factor, mode):
                applied[step] = (year, factor)
        return applied

    def _replay_checked(
        self,
        det: StationDetection,
        detected: dict[int, DetectionRecord],
        allowed: list[int],
        mode: CorrectionMode,
    ) -> dict[int, tuple[int, float]]:
        """Like :meth:`_replay`, for corrections that went through the final check."""
        years = {step: year for step in allowed if (year := self._resolve(detected[step])) is not None}
        while True:
            applied = {step: (year, detected[step].factor) for step, year in years.items()}
            for step, year in years.items():
                in_run = [(r.break_year, r.factor) for s, r in detected.items() if s != step and r.break_year]
                others = [pair for s, pair in applied.items() if s != step]
                applied[step] = (year, self._factor(det, detected[step], year, in_run, others, mode))
            accepted = {
                step: year
                for step, (year, factor) in applied.items()
                if self._accepts(det, detected[step], step, year, factor, mode)
            }
            if len(accepted) == len(years):
                return applied
            years = accepted  # the factors of the others depend on the rejected ones

    def _accepts(  # noqa: PLR0913
        self,
        det: StationDetection,
        rec: DetectionRecord,
        step: int,
        year: int,
        factor: float,
        mode: CorrectionMode,
    ) -> bool:
        """Whether the correction passes the magnitude filter and the predicate."""
        magnitude = abs(factor - 1.0) if mode == "ratio" else abs(factor)
        if magnitude < self._cfg.min_correction_magnitude:
            return False
        if self._cfg.predicate is None:
            return True
        info = BreakInfo(
            station_id=det.station_id,
            break_year=year,
            factor=factor,
            step=step,
            mode=mode,
            test_results=rec.test_results,
            n_neighbors=len(det.neighbors_by_step.get(step, [])),
        )
        return self._cfg.predicate(info)

    def _resolve(self, rec: DetectionRecord) -> int | None:
        """Apply consensus + tiebreak; return the break year, or None to reject the break."""
        cfg = self._cfg
        passing = [
            r
            for r in rec.test_results
            if r.is_significant
            and _edge_safe(r, cfg.min_years_from_end)
            and r.relative_signal >= cfg.min_relative_signal
        ]
        if not passing:
            return None
        if cfg.consensus == "strongest_signal":
            best = max(rec.test_results, key=lambda r: r.relative_signal)
            if best not in passing:
                return None
            passing = [best]
        elif cfg.tiebreak != "strongest_signal":
            n_total = len(rec.test_results)
            required = {"unanimous": n_total, "majority": n_total // 2 + 1}.get(cfg.consensus, 1)
            years = [r.break_year for r in passing]
            if len(passing) < required or max(years) - min(years) > cfg.break_window_years:
                return None

        if rec.break_year in {r.break_year for r in passing}:
            return rec.break_year
        # The filters exclude the year run() used. Another year needs a new factor.
        if rec.q_series is None and rec.break_year in {r.break_year for r in rec.test_results}:
            return None
        return max(passing, key=lambda r: r.relative_signal).break_year

    @staticmethod
    def _factor(  # noqa: PLR0913
        det: StationDetection,
        rec: DetectionRecord,
        year: int,
        in_run: list[tuple[int, float]],
        applied: list[tuple[int, float]],
        mode: CorrectionMode,
    ) -> float:
        """Return the factor at *year*, given the earlier corrections that are applied."""
        if year == rec.break_year and in_run == applied:
            return rec.factor
        if rec.q_series is None or (mode == "ratio" and any(f == 0 for _, f in in_run)):
            warnings.warn(
                f"{det.station_id}: the detection stores no Q-series (saved by an older rucola), so a factor "
                "cannot be re-estimated for the changed corrections (or one of them has a factor of 0, which "
                "cannot be taken out); the one from run() is used.",
                stacklevel=2,
            )
            return rec.factor
        # Swap run()'s corrections for the applied ones in the Q-series
        q = swap_corrections(pl.Series("q", rec.q_series, dtype=pl.Float64), det.years, in_run, applied, mode)
        # After the final check q holds only the values behind the factor at the break year
        checked = rec.final_check == "kept" and year == rec.break_year
        values = q if checked else supported_values(q, det.years, rec.test_results, year)
        return compute_correction_factor(values, det.years, year, mode)

    def _evidence(self, rec: DetectionRecord, year: int) -> tuple[bool, float, float]:
        """Strength of the strongest test that points to *year*."""
        supporting = [r for r in rec.test_results if r.break_year == year] or rec.test_results
        return max(strength(r) for r in supporting)
