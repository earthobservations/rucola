"""RunConfig(final_check=True): test every correction again once the six steps are done.

The networks are seeded simulations from ``benchmarks/synthetic.py``, picked
because they show the case under test.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import rucola
from benchmarks.synthetic import Mode, Network, NetworkConfig, make_network
from rucola import _final_check
from rucola._algorithms import (
    build_correlation_cache,
    build_reference_series,
    compute_correction_factor,
    compute_q_series,
    select_neighbors,
)

if TYPE_CHECKING:
    from pathlib import Path

# Network 44 (ratio): stations lose all, one of two, or none of their corrections
_MIXED = (44, "ratio")
# Network 3 (difference): a station with two breaks, and two break-free stations corrected by the six steps
_TWO = (3, "difference")
_WINDOW = 2  # years


def _network(which: tuple[int, Mode]) -> tuple[Network, rucola.Rucola]:
    network = make_network(*which)
    return network, rucola.Rucola.from_polars(network.values(), network.stations())


def _run(which: tuple[int, Mode], **config: Any) -> rucola.DetectionResult:  # noqa: ANN401
    return _network(which)[1].run(rucola.RunConfig(mode=which[1], **config))


def _breaks(result: rucola.HomogenizationResult) -> dict[str, list[int]]:
    return {sid: r.break_years for sid, r in result.station_results.items()}


def _assert_same_as_run(detection: rucola.DetectionResult) -> None:
    """normalize() with the defaults gives what run() recorded."""
    result = detection.normalize()
    for sid, det in detection.station_detections.items():
        station = result.station_results[sid]
        assert station.corrections == sorted(det.corrections, key=lambda c: c.break_year)
        assert station.group == det.group
        assert station.annual_corrected.to_list() == det.annual_corrected.to_list()


def _independent_factor(
    network: Network,
    result: rucola.HomogenizationResult,
    sid: str,
    year: int,
    others: list[rucola.CorrectionRecord],
) -> float:
    """Estimate a factor from scratch: *sid* with *others* applied against the corrected series of the rest."""
    wide = pl.DataFrame(
        {"year": result.station_results[sid].years} | {s: r.annual_corrected for s, r in result.station_results.items()}
    )
    series = result.station_results[sid].annual_original
    for c in others:
        series = rucola.apply_correction(series, wide["year"], c.break_year, c.factor, network.mode)
    wide = wide.with_columns(series.alias(sid))
    neighbors = select_neighbors(sid, network.stations(), wide, corr_cache=build_correlation_cache(wide, for_ids=[sid]))
    q = compute_q_series(wide[sid], build_reference_series(wide, neighbors, network.mode), network.mode)
    return compute_correction_factor(q, wide["year"], year, network.mode)


def test_break_free_station_loses_its_correction() -> None:
    """A correction that only the breaks of the neighbors caused is dropped and listed."""
    network, r = _network(_TWO)
    off = r.run(rucola.RunConfig(mode="difference")).normalize().station_results
    on = r.run(rucola.RunConfig(mode="difference", final_check=True)).normalize().station_results

    assert not network.breaks["S02"]
    assert off["S02"].n_corrections == 1
    assert on["S02"].n_corrections == 0
    assert on["S02"].group == "H4"
    assert on["S02"].annual_corrected.equals(on["S02"].annual_original)
    assert on["S02"].dropped_by_final_check == off["S02"].corrections


def test_real_breaks_stay_and_their_factors_are_estimated_again() -> None:
    """Both breaks of a station stay; each factor holds with the other one applied."""
    network, r = _network(_TWO)
    off = r.run(rucola.RunConfig(mode="difference")).normalize()
    on = r.run(rucola.RunConfig(mode="difference", final_check=True)).normalize()
    before, after = off.station_results["S01"].corrections, on.station_results["S01"].corrections

    true = [b.year for b in network.breaks["S01"]]
    assert len(true) == len(after)
    assert all(abs(c.break_year - y) <= _WINDOW for c, y in zip(after, true, strict=True))
    assert [c.break_year for c in after] == [c.break_year for c in before]
    assert all(a.factor != b.factor for a, b in zip(after, before, strict=True))
    for i, c in enumerate(after):
        expected = _independent_factor(network, on, "S01", c.break_year, [after[1 - i]])
        # The references moved by the last estimate of all factors, so only nearly equal
        assert c.factor == pytest.approx(expected, abs=0.02)


def test_groups_of_stations_that_lose_corrections() -> None:
    """The label is that of one more test of the series with what is left."""
    off = _run(_MIXED).normalize().station_results
    on = _run(_MIXED, final_check=True).normalize().station_results

    # One of two corrections dropped, the series with the other one tests homogeneous
    assert (off["S02"].group, off["S02"].n_corrections) == ("HCC6", 2)
    assert (on["S02"].group, on["S02"].n_corrections) == ("HC4", 1)
    # All dropped, but the series still shows a break elsewhere
    assert (on["S05"].group, on["S05"].n_corrections) == ("I4", 0)
    assert (on["S09"].group, on["S09"].n_corrections) == ("H4", 0)
    for sid, station in on.items():
        assert station.n_corrections + len(station.dropped_by_final_check) == off[sid].n_corrections


def test_default_is_off_and_leaves_no_trace() -> None:
    """Without the option nothing is marked and the saved results have no new keys."""
    assert rucola.RunConfig().final_check is False
    detection = _run(_MIXED)
    result = detection.normalize()

    assert detection.run_config is not None
    assert detection.run_config["final_check"] is False
    assert all(
        r.final_check is None for d in detection.station_detections.values() for r in d.detections_by_step.values()
    )
    assert all(not r.dropped_by_final_check for r in result.station_results.values())
    assert '"final_check"' not in json.dumps(detection.to_dict()["station_detections"])
    assert '"dropped_by_final_check"' not in json.dumps(result.to_dict())


@pytest.mark.parametrize("config", [{}, {"correlation_method": "first_difference"}, {"rank_by": "p_value"}])
def test_normalize_gives_what_run_recorded(config: dict) -> None:
    """Default normalization equals run(), also with other correlations and ranking."""
    for which in (_MIXED, _TWO):
        _assert_same_as_run(_run(which, final_check=True, **config))


def test_several_tests() -> None:
    """With consensus the check works as the steps do, and the stricter tiebreak still applies."""
    tests = [rucola.SNHTTest(), rucola.BuishandTest(), rucola.WorsleyTest()]
    detection = _run(_MIXED, final_check=True, tests=tests, rank_by="p_value")

    _assert_same_as_run(detection)
    strict = detection.normalize(rucola.NormalizationConfig(consensus="unanimous", tiebreak="skip"))
    default = detection.normalize()
    for sid, years in _breaks(strict).items():
        assert set(years) <= set(default.station_results[sid].break_years)
    # A year filter that moves breaks must cope with the stored Q-series
    detection.normalize(rucola.NormalizationConfig(min_years_from_end=20))


def test_custom_test_class() -> None:
    """A test of the user's own is used for the check too."""

    class Own(rucola.SNHTTest):
        calls = 0

        @property
        def name(self) -> str:
            return "own"

        def detect(self, q_series: pl.Series, years: pl.Series) -> rucola.TestResult:
            type(self).calls += 1
            return super().detect(q_series, years)

    _run(_MIXED, tests=[Own()])
    without, Own.calls = Own.calls, 0
    own = _run(_MIXED, tests=[Own()], final_check=True)

    assert Own.calls > without
    assert _breaks(own.normalize()) == _breaks(_run(_MIXED, final_check=True).normalize())


@pytest.mark.parametrize(
    "config",
    [
        rucola.NormalizationConfig(predicate=rucola.StepIn({61})),
        rucola.NormalizationConfig(predicate=rucola.StepIn({62})),
        rucola.NormalizationConfig(max_corrections_per_station=1),
    ],
)
def test_rejecting_one_correction_estimates_the_other_again(config: rucola.NormalizationConfig) -> None:
    """The factor left no longer assumes the rejected correction."""
    network, r = _network(_TWO)
    detection = r.run(rucola.RunConfig(mode="difference", final_check=True))
    full = detection.normalize()
    subset = detection.normalize(config)
    [kept] = subset.station_results["S01"].corrections
    [same] = [c for c in full.station_results["S01"].corrections if c.break_year == kept.break_year]

    assert kept.factor != same.factor
    expected = _independent_factor(network, full, "S01", kept.break_year, [])
    assert kept.factor == pytest.approx(expected, abs=0.02)
    assert subset.station_results["S01"].group == "IC4"


def test_rejecting_everything_and_overrides() -> None:
    """The check's own drops stay listed whatever normalize() is told."""
    detection = _run(_TWO, final_check=True)
    default = detection.normalize()
    nothing = detection.normalize(rucola.NormalizationConfig(predicate=rucola.StationIn(set())))

    assert all(not years for years in _breaks(nothing).values())
    assert nothing.station_results["S01"].group == "I4"
    assert (
        nothing.station_results["S02"].dropped_by_final_check == default.station_results["S02"].dropped_by_final_check
    )

    override = detection.normalize(rucola.NormalizationConfig(overrides={"S01": [(2000, 0.5)]}))
    assert override.station_results["S01"].break_years == [2000]
    for sid in override.station_results:
        if sid != "S01":
            assert override.station_results[sid] == default.station_results[sid]


def test_station_ids_give_the_results_of_a_full_run() -> None:
    """The check covers all stations, whichever are reported."""
    full = _run(_MIXED, final_check=True).normalize()
    some = _run(_MIXED, final_check=True, station_ids=["S02", "S05"]).normalize()

    assert list(some.station_results) == ["S02", "S05"]
    for sid, station in some.station_results.items():
        assert station == full.station_results[sid]


def test_round_trip(tmp_path: Path) -> None:
    """Saved and loaded results keep the check, and apply_to() works on them."""
    network, r = _network(_MIXED)
    detection = r.run(rucola.RunConfig(mode="ratio", final_check=True))
    detection.to_json(tmp_path / "detection.json")
    loaded = rucola.DetectionResult.from_json(tmp_path / "detection.json")
    result = loaded.normalize()
    result.to_json(tmp_path / "result.json")
    again = rucola.HomogenizationResult.from_json(tmp_path / "result.json")

    assert loaded.station_detections == detection.station_detections
    assert again.station_results == detection.normalize().station_results
    assert again.run_config is not None
    assert rucola.RunConfig.from_dict(again.run_config).final_check is True
    config = rucola.NormalizationConfig(predicate=rucola.StepIn({62}))
    assert loaded.normalize(config).station_results == detection.normalize(config).station_results

    annual = again.apply_to(network.values())
    for sid, station in again.station_results.items():
        corrected = annual.filter(pl.col("station_id") == sid).sort("date")["value"]
        assert corrected.to_list() == pytest.approx(station.annual_corrected.drop_nulls().to_list())


def test_results_saved_without_the_new_fields_load() -> None:
    """The new keys are optional."""
    result = _run(_MIXED).normalize()
    saved = result.to_dict()
    saved["run_config"].pop("final_check")

    assert rucola.HomogenizationResult.from_dict(saved).station_results == result.station_results
    assert rucola.RunConfig.from_dict(saved["run_config"]).final_check is False


def test_markdown_shows_what_was_dropped() -> None:
    """Dropped corrections are told apart from breaks that were never applied."""
    markdown = _run(_MIXED, final_check=True).to_markdown()

    assert "| dropped |" in markdown
    assert "dropped by the final check" in markdown


def test_callbacks_are_unchanged() -> None:
    """on_step gets the same calls with and without the check."""
    calls: dict[bool, list[int]] = {False: [], True: []}
    for check, steps in calls.items():
        _run(_MIXED, final_check=check, on_step=lambda step, _, steps=steps: steps.append(step))

    assert calls[True] == calls[False] == [2, 3, 4, 5, 6, 7]


def test_untestable_corrections_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A correction that cannot be tested again stays as run() estimated it."""
    plain = _run(_MIXED)

    def untestable(states, mode, frame, _retest, found_year, weakness) -> None:  # noqa: ANN001
        _final_check.final_check(states, mode, frame, lambda *_: None, found_year, weakness)

    monkeypatch.setattr(rucola, "final_check", untestable)
    checked = _run(_MIXED, final_check=True)

    _assert_same_as_run(checked)
    for sid, det in checked.station_detections.items():
        assert det.corrections == plain.station_detections[sid].corrections
        assert det.group == plain.station_detections[sid].group
    # The stored Q-series still give the factor when the other correction is rejected
    config = rucola.NormalizationConfig(predicate=rucola.StepIn({62}))
    for sid, station in checked.normalize(config).station_results.items():
        expected = plain.normalize(config).station_results[sid].corrections
        assert [c.factor for c in station.corrections] == pytest.approx([c.factor for c in expected])


def test_warns_if_the_rounds_run_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap is a safeguard and says so."""
    monkeypatch.setattr(_final_check, "_MAX_ROUNDS", 1)

    with pytest.warns(UserWarning, match="still dropped corrections after 1 rounds"):
        _run(_MIXED, final_check=True)


# ── final_check() with scripted callbacks ────────────────────────────────────

_YEARS = pl.Series("year", range(1961, 2021))
_UNTESTABLE = "untestable"
_BREAK = 1990


def _found(year: int | None, start: int = 1961, end: int = 2020) -> rucola.TestResult:
    """Make a test result with a break in *year*, or none, on the segment from *start* to *end*."""
    return rucola.TestResult(
        test_name="snht",
        is_significant=year is not None,
        break_year=year or start,
        test_statistic=20.0,
        critical_value=10.0,
        n_years=end - start + 1,
        segment_start=start,
        segment_end=end,
    )


def _steps(*steps: tuple[int, float]) -> pl.Series:
    """Make a Q-series (difference mode) that lies *size* lower before each *year*."""
    return pl.Series("q", [-sum(size for year, size in steps if y < year) for y in _YEARS], dtype=pl.Float64)


def _state(
    sid: str,
    corrections: list[tuple[int, int, float]],
    *,
    q: pl.Series | None = None,
    results: list[rucola.TestResult] | None = None,
    mode: Mode = "difference",
) -> rucola._StationState:
    """Make a station as run() leaves it, with corrections given as (step, break_year, factor)."""
    original = pl.Series(sid, [10.0] * len(_YEARS))
    state = rucola._StationState(  # noqa: SLF001
        station_id=sid, annual_original=original, annual_current=original, years=_YEARS
    )
    for step, year, factor in corrections:
        state.annual_current = rucola.apply_correction(state.annual_current, _YEARS, year, factor, mode)
        state.corrections.append(rucola.CorrectionRecord(step=min(step, 6), break_year=year, factor=factor))
        state.detections_by_step[step] = rucola.DetectionRecord(
            step=step,
            break_year=year,
            factor=factor,
            test_results=results or [],
            was_applied=True,
            q_series=(_steps() if q is None else q).to_list(),
        )
    return state


def _check(
    states: dict[str, rucola._StationState],
    retest: Any,  # noqa: ANN401
    *,
    mode: Mode = "difference",
    weakness: Any = lambda _: 0.0,  # noqa: ANN401
) -> None:
    """Run final_check; a break is found where the first test result says so."""

    def frame() -> pl.DataFrame:
        return pl.DataFrame({"year": _YEARS} | {sid: s.annual_current for sid, s in states.items()})

    def found_year(results: list[rucola.TestResult]) -> int | None:
        return results[0].break_year if results[0].is_significant else None

    _final_check.final_check(states, mode, frame, retest, found_year, weakness)


def _scripted(*answers: int | str | None) -> Any:  # noqa: ANN401
    """Make a retest that answers each call in turn with a break year, no break or "untestable"."""
    left = iter(answers)

    def retest(*_: object) -> tuple[pl.Series, list[rucola.TestResult]] | None:
        answer = next(left)
        return None if answer == _UNTESTABLE else (_steps(), [_found(answer if isinstance(answer, int) else None)])

    return retest


@pytest.mark.parametrize(("distance", "kept"), [(-3, False), (-2, True), (0, True), (2, True), (3, False)])
def test_a_break_within_two_years_confirms(distance: int, *, kept: bool) -> None:
    """Two years off is near enough, three are not."""
    state = _state("A", [(2, 1990, 1.0)])

    _check({"A": state}, _scripted(*[1990 + distance] * 2, None))

    assert bool(state.corrections) is kept


def test_the_weakest_unconfirmed_correction_goes_first() -> None:
    """Neither is confirmed while both are applied; without the weaker one the other is."""
    state = _state("A", [(61, 2000, 5.0), (62, 1980, 1.0)])

    def retest(_wide: pl.DataFrame, _sid: str, series: pl.Series) -> tuple[pl.Series, list[rucola.TestResult]]:
        other = series[0] - 10.0  # the other correction, if it is still applied
        year = None if other else 1980
        return pl.Series("q", [other] * len(_YEARS)), [_found(year)]

    _check({"A": state}, retest, weakness=lambda q: q[0])

    # Testing 2000 leaves the other one's 1.0 applied, the weaker signal
    assert [c.break_year for c in state.corrections] == [1980]


def test_all_stations_of_a_round_see_the_same_references() -> None:
    """A station dropped in a round still counts as corrected for the others until the next."""
    states = {"A": _state("A", [(2, 1990, 1.0)]), "B": _state("B", [(2, 1990, 1.0)])}
    seen = []

    def retest(wide: pl.DataFrame, sid: str, _series: pl.Series) -> tuple[pl.Series, list[rucola.TestResult]]:
        if sid == "B":
            seen.append(wide["A"][0])
        return _steps(), [_found(None if sid == "A" else 1990)]

    _check(states, retest)

    assert seen[:2] == [11.0, 10.0]  # round 1, then round 2 without the correction of A


@pytest.mark.parametrize(
    ("step_5", "final", "group"),
    [
        (False, None, "HC4"),
        (False, 1975, "IC4"),
        (False, _UNTESTABLE, "UNTESTABLE"),
        (True, None, "HC5"),
        (True, 1975, "IC5"),
    ],
)
def test_label_with_one_correction_left(final: int | str | None, group: str, *, step_5: bool) -> None:
    """HC5 and IC5 if step 5 had tested the station, UNTESTABLE if the last test cannot run."""
    state = _state("A", [(61, 2000, 1.0), (62, 1980, 1.0)])
    if step_5:
        state.detections_by_step[5] = rucola.DetectionRecord(step=5, break_year=1980, factor=1.0)

    # 2000 confirmed, 1980 not; 2000 again without it, once more in round 2; then the label
    _check({"A": state}, _scripted(2000, None, 2000, 2000, final))

    assert state.group == group
    assert [c.break_year for c in state.corrections] == [2000]


@pytest.mark.parametrize(("final", "group"), [(None, "H4"), (1975, "I4"), (_UNTESTABLE, "UNTESTABLE")])
def test_label_with_no_correction_left(final: int | str | None, group: str) -> None:
    """Step 5 does not matter once no correction is left."""
    state = _state("A", [(4, 1990, 1.0)])
    state.detections_by_step[5] = rucola.DetectionRecord(step=5, break_year=None, factor=0.0)

    _check({"A": state}, _scripted(None, final))

    assert state.group == group


@pytest.mark.parametrize(
    ("results", "last_year"),
    [
        # Found a year off after leaving out the last value
        ([_found(1991, end=2019)], 2019),
        # Of several tests, what one of those behind the break left out stays out
        ([_found(1990), _found(1992, end=2019), _found(1988, end=2018)], 2018),
        # Also of a test that puts its break in another year
        ([_found(1990), _found(2005, end=2018)], 2018),
    ],
)
def test_values_left_out_by_the_retest_stay_out_of_the_factor(results: list[rucola.TestResult], last_year: int) -> None:
    """The values after *last_year*, far off the rest, must not move the factor."""
    state = _state("A", [(2, _BREAK, 1.0)])
    q = pl.Series("q", [-1.0 if y < _BREAK else 100.0 if y > last_year else 0.0 for y in _YEARS])

    _check({"A": state}, lambda *_: (q, results))

    assert state.corrections[0].factor == pytest.approx(1.0)


def test_untestable_correction_stores_the_values_behind_its_factor() -> None:
    """normalize() does not restrict them again, so q must not hold the values run() left out."""
    state = _state("A", [(2, 1990, 1.0)], results=[_found(1990, end=2019)])

    _check({"A": state}, _scripted(_UNTESTABLE))

    q = state.detections_by_step[2].q_series
    assert q is not None
    assert q[-1] is None
    assert q[-2] is not None


@pytest.mark.parametrize("rejected", [2000, 1980])
def test_normalize_estimates_the_remaining_factor_exactly(rejected: int) -> None:
    """Rejecting the later or the earlier break gives the factor of the series without it."""
    true = {2000: 5.0, 1980: 1.0}
    observed = _steps(*true.items())  # the Q-series of the uncorrected station
    state = _state("A", [(61, 2000, 5.5), (62, 1980, 0.8)], results=[_found(2000), _found(1980)], q=observed)
    state.detections_by_step[61].test_results = [_found(2000)]
    state.detections_by_step[62].test_results = [_found(1980)]

    def retest(_wide: pl.DataFrame, _sid: str, series: pl.Series) -> tuple[pl.Series, list[rucola.TestResult]]:
        q = observed + (series - state.annual_original)
        # The correction under test is the one that is not applied
        year = 2000 if series[25] == series[-1] else 1980  # is the later one applied?
        return q, [_found(year)]

    _check({"A": state}, retest)
    detection = rucola.DetectionResult(
        station_detections={
            "A": rucola.StationDetection(
                station_id="A",
                group=state.group,
                annual_original=state.annual_original,
                annual_corrected=state.annual_current,
                years=_YEARS,
                detections_by_step=state.detections_by_step,
                corrections=state.corrections,
            )
        },
        parameter="test",
        mode="difference",
    )
    [kept] = (
        detection.normalize(rucola.NormalizationConfig(predicate=~rucola.YearBetween(min=rejected, max=rejected)))
        .station_results["A"]
        .corrections
    )

    expected = compute_correction_factor(observed, _YEARS, kept.break_year, "difference")
    assert kept.factor == pytest.approx(expected)
    assert kept.factor != pytest.approx(next(c.factor for c in state.corrections if c.break_year == kept.break_year))


def test_a_factor_of_zero_cannot_be_taken_out_again() -> None:
    """run() applied a factor of 0 before the other correction: no error, and no Q-series to re-estimate."""
    state = _state("A", [(61, 2000, 0.0), (62, 1980, 2.0)], mode="ratio")
    q = pl.Series("q", [1.0 if y < _BREAK else 2.0 for y in _YEARS])
    answers = iter([2000, 1980] * 2)

    _check({"A": state}, lambda *_: (q, [_found(next(answers, 1980))]), mode="ratio")

    assert state.detections_by_step[62].q_series is None


# ── The callbacks run() passes to final_check() ──────────────────────────────


def _callbacks(
    monkeypatch: pytest.MonkeyPatch,
    tests: list[rucola.HomogenizationTest],
    **config: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Return what run() hands to the final check."""
    taken: dict[str, Any] = {}

    def capture(states, _mode, frame, retest, found_year, weakness) -> None:  # noqa: ANN001
        taken.update(states=states, wide=frame(), retest=retest, found_year=found_year, weakness=weakness)

    monkeypatch.setattr(rucola, "final_check", capture)
    _run(_TWO, tests=tests, final_check=True, **config)
    return taken


def test_confirmation_needs_the_consensus(monkeypatch: pytest.MonkeyPatch) -> None:
    """One test of three does not confirm under majority."""
    tests: list[rucola.HomogenizationTest] = [rucola.SNHTTest(), rucola.BuishandTest(), rucola.WorsleyTest()]
    found_year = _callbacks(monkeypatch, tests)["found_year"]

    assert found_year([_found(1990), _found(None), _found(None)]) is None
    assert found_year([_found(1990), _found(1991), _found(None)]) in (1990, 1991)


@pytest.mark.parametrize(("rank_by", "weaker"), [("p_value", "a"), ("relative_signal", "b")])
def test_weakness_follows_rank_by(monkeypatch: pytest.MonkeyPatch, rank_by: str, weaker: str) -> None:
    """Of two signals that relative_signal and p_value order differently, rank_by says which is weaker."""
    test = rucola.SNHTTest()
    weakness = _callbacks(monkeypatch, [test], rank_by=rank_by)["weakness"]
    # a: 5 times its critical value, but a small statistic and so a large p-value; b: the other way round
    signals = {"a": replace(_found(1990), test_statistic=5.0, critical_value=1.0), "b": _found(1990)}
    monkeypatch.setattr(test, "detect", lambda q, _years: signals[q.name])

    keys = {name: weakness(pl.Series(name, [0.0])) for name in signals}

    assert min(keys, key=lambda name: keys[name]) == weaker


def test_normalize_leaves_out_values_at_a_year_the_check_did_not_use() -> None:
    """A checked correction that moves is estimated as the test behind its new year asks."""
    q = pl.Series("q", [-1.0 if y < _BREAK else 100.0 if y == _YEARS[-1] else 0.0 for y in _YEARS])
    state = _state("A", [(4, 1970, 1.0)], q=q, results=[_found(1970), _found(_BREAK, end=2019)])
    state.detections_by_step[4].final_check = "kept"
    detection = rucola.DetectionResult(
        station_detections={
            "A": rucola.StationDetection(
                station_id="A",
                group="HC4",
                annual_original=state.annual_original,
                annual_corrected=state.annual_current,
                years=_YEARS,
                detections_by_step=state.detections_by_step,
                corrections=state.corrections,
            )
        },
        parameter="test",
        mode="difference",
    )

    # 1970 is less than 10 years from the start, so the break moves to the other test's year
    [moved] = detection.normalize(rucola.NormalizationConfig(min_years_from_end=10)).station_results["A"].corrections

    assert moved.break_year == _BREAK
    assert moved.factor == pytest.approx(1.0)


def test_normalize_leaves_out_what_a_test_with_another_year_left_out() -> None:
    """A correction that moves keeps out what the test behind the old year left out."""
    q = pl.Series("q", [-1.0 if y < _BREAK else 100.0 if y == _YEARS[-1] else 0.0 for y in _YEARS])
    state = _state("A", [(4, 1970, 1.0)], q=q, results=[_found(1970, end=2019), _found(_BREAK)])
    detection = rucola.DetectionResult(
        station_detections={
            "A": rucola.StationDetection(
                station_id="A",
                group="HC4",
                annual_original=state.annual_original,
                annual_corrected=state.annual_current,
                years=_YEARS,
                detections_by_step=state.detections_by_step,
                corrections=state.corrections,
            )
        },
        parameter="test",
        mode="difference",
    )

    # 1970 is less than 10 years from the start, so the break moves to the other test's year
    [moved] = detection.normalize(rucola.NormalizationConfig(min_years_from_end=10)).station_results["A"].corrections

    assert moved.break_year == _BREAK
    assert moved.factor == pytest.approx(1.0)


def test_retest_leaves_out_what_a_test_with_another_year_left_out() -> None:
    """The second test puts the break 15 years off, without the outlier in the last year."""
    state = _state("A", [(2, _BREAK, 1.0)])
    q = _steps((_BREAK, 1.0)).scatter(len(_YEARS) - 1, 8.0)
    results = [_found(_BREAK), _found(1975, end=2019)]

    _check({"A": state}, lambda *_: (q, results))

    [correction] = state.corrections
    assert correction.factor == pytest.approx(1.0)


def test_retest_looks_past_outliers_at_the_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """The check runs the tests as the steps do."""
    taken = _callbacks(monkeypatch, [rucola.SNHTTest()])
    original = taken["states"]["S01"].annual_original
    spike = original.scatter(len(original) - 1, original[-1] + 8.0)

    _, [result] = taken["retest"](taken["wide"], "S01", spike)

    assert result.segment_end == taken["states"]["S01"].years[-2]


def test_an_end_outlier_does_not_flip_the_sign() -> None:
    """The re-test finds the break a year off, past an outlier that must not enter the factor."""
    network = make_network("e/1183", "difference", NetworkConfig(share_broken=0.8, share_two=0.3))
    outliers = {("S02", 2019): 8.0, ("S08", 1961): -5.0, ("S00", 1961): 5.0}
    network = replace(
        network,
        observed={s: {y: v + outliers.get((s, y), 0.0) for y, v in x.items()} for s, x in network.observed.items()},
    )
    r = rucola.Rucola.from_polars(network.values(), network.stations())

    [c] = r.run(rucola.RunConfig(mode="difference", final_check=True)).station_detections["S02"].corrections
    [true] = network.breaks["S02"]

    assert c.factor == pytest.approx(true.size, abs=0.1)
