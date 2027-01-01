"""Optional final check of the corrections of :meth:`rucola.Rucola.run` (not part of the paper).

The references of steps 2 and 4 still contain breaks of their own, which can show
up in the Q-series of a station that has none. So once the six steps are done,
every correction is tested again against references from the corrected series.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from rucola._algorithms import apply_correction, compute_correction_factor
from rucola._normalization import supported_values, swap_corrections
from rucola._results import CorrectionRecord

if TYPE_CHECKING:
    from collections.abc import Callable

    from rucola import _StationState
    from rucola._algorithms import CorrectionMode, GroupLabel
    from rucola._homogeneity import TestResult
    from rucola._results import DetectionRecord

    # The Q-series of a series and the test results on it; None if it cannot be tested
    Retest = Callable[[pl.DataFrame, str, pl.Series], tuple[pl.Series, list[TestResult]] | None]

_WINDOW = 2  # years a break may lie from the correction it confirms
_MAX_ROUNDS = 50  # a safeguard: rounds only drop corrections, so they end by themselves
_STEP_5 = 5  # recorded only for the stations corrected at step 4


@dataclass
class _Item:
    """A correction under test."""

    record: DetectionRecord
    correction: CorrectionRecord
    q: list[float | None]  # the values of the Q-series behind its factor, None elsewhere
    assumed: list[tuple[int, float]]  # the other corrections of the station contained in q


def _pairs(items: list[_Item], without: int | None = None) -> list[tuple[int, float]]:
    """Return (break_year, factor) of the corrections, all or all but one."""
    return [(x.correction.break_year, x.correction.factor) for j, x in enumerate(items) if j != without]


def _series(state: _StationState, pairs: list[tuple[int, float]], mode: CorrectionMode) -> pl.Series:
    """Return the original series of the station with these corrections."""
    annual = state.annual_original
    for year, factor in pairs:
        annual = apply_correction(annual, state.years, year, factor, mode)
    return annual


def final_check(  # noqa: PLR0913
    states: dict[str, _StationState],
    mode: CorrectionMode,
    frame: Callable[[], pl.DataFrame],
    retest: Retest,
    found_year: Callable[[list[TestResult]], int | None],
    weakness: Callable[[pl.Series], Any],
) -> None:
    """Drop the corrections that a new test does not confirm and estimate the others again.

    A correction is confirmed if the original series, with the other corrections
    of the station applied, has a break within two years of it. Of those that are
    not, the weakest goes first; a correction that cannot be tested stays. The
    references are the current series of all stations, so this repeats until
    nothing is dropped. ``states`` is changed in place.
    """
    kept = {sid: items for sid, state in states.items() if (items := _items(state))}
    dropped: set[str] = set()
    for _ in range(_MAX_ROUNDS):
        wide = frame()  # all stations of a round are tested against the same references
        changed = False
        for sid, items in kept.items():
            state = states[sid]
            while True:
                found = [retest(wide, sid, _series(state, _pairs(items, i), mode)) for i in range(len(items))]
                i = _weakest_unconfirmed(items, found, found_year, weakness)
                if i is None:
                    break
                record = items.pop(i).record
                record.was_applied, record.q_series, record.final_check = False, None, "dropped"
                dropped.add(sid)
                changed = True
            kept[sid] = _estimate_again(state, items, found, mode)

        # Only now, so that the order of the stations does not matter
        for sid, items in kept.items():
            states[sid].corrections = [x.correction for x in items]
            states[sid].annual_current = _series(states[sid], _pairs(items), mode)
        if not changed:
            break
    else:
        warnings.warn(
            f"The final check still dropped corrections after {_MAX_ROUNDS} rounds; the remaining ones were not "
            "all tested again.",
            stacklevel=3,
        )

    for sid, items in kept.items():
        _record(states[sid], items, mode)
    _relabel(states, dropped, frame(), retest, found_year)


def _items(state: _StationState) -> list[_Item]:
    """Return the corrections of a station as run() left them."""
    # The applied records and the corrections are in the same (step) order
    records = [r for _, r in sorted(state.detections_by_step.items()) if r.was_applied]
    items = []
    for record, correction in zip(records, state.corrections, strict=True):
        q = pl.Series("q", record.q_series, dtype=pl.Float64)
        # As run() estimated the factor, in case the correction cannot be tested again
        q = supported_values(q, state.years, record.test_results, correction.break_year)
        items.append(_Item(record, correction, q.to_list(), []))
    for i, item in enumerate(items):
        item.assumed = _pairs(items[:i])  # run() estimated it after the earlier ones
    return items


def _weakest_unconfirmed(
    items: list[_Item],
    found: list[tuple[pl.Series, list[TestResult]] | None],
    found_year: Callable[[list[TestResult]], int | None],
    weakness: Callable[[pl.Series], Any],
) -> int | None:
    """Return the index of the correction to drop next, or None."""
    unconfirmed = []
    for i, (item, new) in enumerate(zip(items, found, strict=True)):
        if new is None:
            continue
        year = found_year(new[1])
        if year is None or abs(year - item.correction.break_year) > _WINDOW:
            unconfirmed.append((weakness(new[0]), i))
    return min(unconfirmed)[1] if unconfirmed else None


def _estimate_again(
    state: _StationState,
    items: list[_Item],
    found: list[tuple[pl.Series, list[TestResult]] | None],
    mode: CorrectionMode,
) -> list[_Item]:
    """Return the items with factors from the new Q-series; one that cannot be tested stays as it is."""
    estimated = []
    for i, (item, new) in enumerate(zip(items, found, strict=True)):
        if new is None:
            estimated.append(item)
            continue
        year = item.correction.break_year
        # The re-test may find the break a little off, so its results within the window count
        q = supported_values(new[0], state.years, new[1], year, _WINDOW)
        factor = compute_correction_factor(q, state.years, year, mode)
        correction = CorrectionRecord(step=item.correction.step, break_year=year, factor=factor)
        estimated.append(_Item(item.record, correction, q.to_list(), _pairs(items, i)))
    return estimated


def _record(state: _StationState, items: list[_Item], mode: CorrectionMode) -> None:
    """Write the kept corrections into their detection records."""
    for i, item in enumerate(items):
        # q gets the other corrections as they are now, so that normalize() can take one out exactly
        others = _pairs(items, i)
        q_series: list[float | None] | None = item.q
        if others != item.assumed:
            if mode == "ratio" and any(factor == 0 for _, factor in item.assumed):
                q_series = None  # a factor of 0 cannot be taken out again
            else:
                q = pl.Series("q", item.q, dtype=pl.Float64)
                q_series = swap_corrections(q, state.years, item.assumed, others, mode).to_list()
        item.record.factor, item.record.q_series = item.correction.factor, q_series
        item.record.final_check = "kept"


def _relabel(
    states: dict[str, _StationState],
    dropped: set[str],
    wide: pl.DataFrame,
    retest: Retest,
    found_year: Callable[[list[TestResult]], int | None],
) -> None:
    """Test the series of the stations that lost a correction, to label them again."""
    for sid in dropped:
        state = states[sid]
        new = retest(wide, sid, state.annual_current)
        group: GroupLabel
        if new is None:
            group = "UNTESTABLE"
        else:
            homogeneous = found_year(new[1]) is None
            if not state.corrections:
                group = "H4" if homogeneous else "I4"
            elif _STEP_5 in state.detections_by_step:
                group = "HC5" if homogeneous else "IC5"
            else:
                group = "HC4" if homogeneous else "IC4"
        state.group = group
