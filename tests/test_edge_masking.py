"""Values near an end of a series must not hide a break further inside it."""

# ruff: noqa: PLR2004  # the boundary cases are clearest with their years written out

from __future__ import annotations

import json
import random
from dataclasses import replace
from datetime import date

import polars as pl
import pytest

import rucola
from benchmarks.synthetic import NetworkConfig, make_network
from rucola._algorithms import compute_correction_factor
from rucola._homogeneity import (
    BuishandTest,
    EasterlingPetersonTest,
    HomogenizationTest,
    SNHTTest,
    TestResult,
    WorsleyTest,
)
from rucola._normalization import supported_values

_MAX_TESTS = [SNHTTest, WorsleyTest, EasterlingPetersonTest]
# Shares of simulated series
_FOUND = 0.85
_GAIN = 0.4
_FALSE_POSITIVES = 0.06
_YEAR_TOLERANCE = 2
_N = 50
_YEARS = pl.Series("year", list(range(1970, 1970 + _N)))
_BREAK_YEAR = 1995
_SERIES = 500


def _noise(
    rng: random.Random, *, step: float = 0.0, last: tuple[float, ...] = (), first: tuple[float, ...] = ()
) -> list[float | None]:
    """Draw unit Gaussian noise, shifted by *step* before 1995, with values added at the ends."""
    q: list[float] = [rng.gauss(0, 1) + (step if year < _BREAK_YEAR else 0.0) for year in _YEARS]
    for i, value in enumerate(first):
        q[i] += value
    for i, value in enumerate(last):
        q[_N - len(last) + i] += value
    return [*q]


def _share_accepted(
    test: HomogenizationTest, *, near: int | None = None, step: float = 0.0, ends: dict[str, tuple[float, ...]]
) -> tuple[float, float]:
    """Share of series with an accepted break: from the whole series only, and as run() does it."""
    rng = random.Random(0)
    whole = past_edges = 0
    for _ in range(_SERIES):
        q = pl.Series("q", _noise(rng, step=step, **ends))
        for i, result in enumerate((test.detect(q, _YEARS), test.detect_past_edges(q, _YEARS))):
            if test.is_inhomogeneous(result) and (near is None or abs(result.break_year - near) <= _YEAR_TOLERANCE):
                whole += i == 0
                past_edges += i == 1
    return whole / _SERIES, past_edges / _SERIES


@pytest.mark.parametrize("ends", [{"last": (6, 6)}, {"first": (6, 6)}, {"last": (6,), "first": (-6,)}])
@pytest.mark.parametrize("test_cls", [SNHTTest, WorsleyTest])
def test_outliers_near_an_end_no_longer_hide_a_break(test_cls: type[HomogenizationTest], ends: dict) -> None:
    """The break of 2 standard deviations is mostly missed with the outliers and found without them."""
    whole, past_edges = _share_accepted(test_cls(), near=_BREAK_YEAR, step=2.0, ends=ends)
    assert past_edges > _FOUND
    assert past_edges - whole > _GAIN


@pytest.mark.parametrize("ends", [{"last": (6, 6)}, {"first": (6, 6)}, {"last": (6,)}, {"first": (4,)}])
@pytest.mark.parametrize("test_cls", _MAX_TESTS)
def test_outliers_near_an_end_create_no_false_breaks(test_cls: type[HomogenizationTest], ends: dict) -> None:
    """Homogeneous series with outliers are flagged no more often than plain noise (alpha = 0.05)."""
    _, past_edges = _share_accepted(test_cls(), ends=ends)
    assert past_edges <= _FALSE_POSITIVES


@pytest.mark.parametrize("ends", [{"last": (3, 3, 3, 3)}, {"last": (3, 3, 3, 3), "first": (-3, -3, -3, -3)}])
@pytest.mark.parametrize("test_cls", _MAX_TESTS)
def test_longer_shift_near_an_end_creates_no_further_false_breaks(
    test_cls: type[HomogenizationTest], ends: dict
) -> None:
    """A shift of four years is not left out: its remainder would be found just outside the guard."""
    whole, past_edges = _share_accepted(test_cls(), ends=ends)
    assert past_edges <= whole + 0.01


def _masked_series() -> pl.Series:
    return pl.Series("q", _noise(random.Random(1), step=2.0, last=(8, 8)))


def test_result_describes_the_shortened_series() -> None:
    """The accepted result is that of the series without the two outliers; detect() is unchanged."""
    test = SNHTTest()
    q = _masked_series()
    whole = test.detect(q, _YEARS)
    result = test.detect_past_edges(q, _YEARS)
    assert not test.is_inhomogeneous(whole)
    assert abs(result.break_year - _BREAK_YEAR) <= 1
    assert result.n_years == _N - 2
    assert (result.segment_start, result.segment_end) == (1970, 2017)
    assert result == test.detect(q[:-2], _YEARS[:-2])


def test_left_out_values_are_counted_without_missing_ones() -> None:
    """The limit is two values, here spread over three years by a gap."""
    values = _noise(random.Random(1), step=2.0, last=(8, 0, 8))
    values[-2] = None
    values[10] = None
    result = SNHTTest().detect_past_edges(pl.Series("q", values), _YEARS)
    assert abs(result.break_year - _BREAK_YEAR) <= 1
    assert (result.segment_end, result.n_years) == (2016, _N - 4)


def test_whole_series_result_is_kept_when_nothing_is_found_without_the_edge() -> None:
    """If the shortened series shows no break either, the rejected result is returned."""
    q = pl.Series("q", _noise(random.Random(2), last=(8, 8)))
    test = SNHTTest()
    result = test.detect_past_edges(q, _YEARS)
    assert result == test.detect(q, _YEARS)
    assert result.is_significant
    assert not test.is_inhomogeneous(result)


class _LargestStepTest(HomogenizationTest):
    """A minimal custom test: the largest difference between the means before and after."""

    @property
    def name(self) -> str:
        return "largest_step"

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        q = q_series.to_list()
        steps = [abs(sum(q[:k]) / k - sum(q[k:]) / (len(q) - k)) for k in range(1, len(q))]
        k = max(range(len(steps)), key=steps.__getitem__)
        return TestResult(self.name, steps[k] > 1, int(years[k + 1]), steps[k], 1.0, len(q), years[0], years[-1])


def test_custom_tests_only_need_detect() -> None:
    """A subclass gets the same treatment without implementing anything else."""
    q = pl.Series("q", [*(2.0 if year < _BREAK_YEAR else 0.0 for year in _YEARS[:-1]), 20.0])
    result = _LargestStepTest().detect_past_edges(q, _YEARS)
    assert result.break_year == _BREAK_YEAR
    assert result.n_years == _N - 1


# ── which results lead to a second run ───────────────────────────────────────


class _Scripted(HomogenizationTest):
    """Returns the break given for the number of values, so that each boundary can be hit exactly."""

    def __init__(
        self, breaks: dict[int, tuple[int, bool]], min_years_from_end: int = 5, min_relative_signal: float = 1.0
    ) -> None:
        super().__init__(min_years_from_end=min_years_from_end, min_relative_signal=min_relative_signal)
        self.breaks = breaks
        self.calls: list[int] = []

    @property
    def name(self) -> str:
        return "scripted"

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        n = q_series.len()
        self.calls.append(n)
        break_year, significant = self.breaks[n]
        return TestResult(self.name, significant, break_year, 1.2, 1.0, n, years[0], years[-1])


def _run_scripted(test: _Scripted, years: list[int]) -> TestResult:
    return test.detect_past_edges(pl.Series("q", [0.0] * len(years)), pl.Series("year", years))


# 20 years with gaps, so that two values span more than three years
_EVERY_SECOND = list(range(2000, 2040, 2))
_CENTRAL = (2020, True)


@pytest.mark.parametrize(
    ("years", "near_end"),
    [
        # four years from the first year: min_years_from_end - 1, two values before
        (_EVERY_SECOND, 2004),
        # the same at the end: 2037 is the fourth year from 2040, two values from it on
        ([*range(2000, 2036, 2), 2037, 2040], 2037),
    ],
)
def test_break_just_inside_the_guard_is_looked_past(years: list[int], near_end: int) -> None:
    """One year inside the guard leads to a second run, at either end."""
    test = _Scripted({20: (near_end, True), 18: _CENTRAL})
    assert _run_scripted(test, years).break_year == _CENTRAL[0]
    assert test.calls == [20, 18]


@pytest.mark.parametrize(
    ("years", "at_guard"),
    [([2000, *range(2003, 2041, 2)], 2005), ([*range(2000, 2036, 2), 2036, 2040], 2036)],
)
def test_weak_break_at_the_guard_is_not_looked_past(years: list[int], at_guard: int) -> None:
    """A break exactly min_years_from_end from an end is rejected for its signal, not for its place."""
    test = _Scripted({20: (at_guard, True), 18: _CENTRAL}, min_relative_signal=1.5)
    assert _run_scripted(test, years).break_year == at_guard
    assert test.calls == [20]


def test_insignificant_peak_near_an_end_is_not_looked_past() -> None:
    """Without a significant break nothing is hidden, so there is no second run."""
    test = _Scripted({20: (2004, False), 18: _CENTRAL})
    assert _run_scripted(test, _EVERY_SECOND).break_year == 2004
    assert test.calls == [20]


def test_three_values_are_not_left_out() -> None:
    """Three values between the break and the end are over the limit."""
    test = _Scripted({20: (2006, True), 17: _CENTRAL}, min_years_from_end=7)
    assert _run_scripted(test, _EVERY_SECOND).break_year == 2006
    assert test.calls == [20]


def test_limit_counts_all_values_left_out_at_an_end() -> None:
    """One value and then two more are three."""
    test = _Scripted({20: (2002, True), 19: (2006, True), 17: _CENTRAL})
    assert _run_scripted(test, _EVERY_SECOND).break_year == 2002
    assert test.calls == [20, 19]


def test_too_few_remaining_values_are_not_tested() -> None:
    """With nine values left there are fewer than twice min_years_from_end."""
    years = list(range(2000, 2022, 2))
    test = _Scripted({11: (2004, True), 9: (2012, True)})
    assert _run_scripted(test, years).break_year == 2004
    assert test.calls == [11]


class _AcceptsAnyBreak(_Scripted):
    def is_inhomogeneous(self, result: TestResult) -> bool:
        return result.is_significant


def test_accepted_result_near_an_end_is_kept() -> None:
    """A test with its own rules for the ends keeps what it accepts."""
    test = _AcceptsAnyBreak({20: (2004, True), 18: _CENTRAL})
    assert _run_scripted(test, _EVERY_SECOND).break_year == 2004
    assert test.calls == [20]


def test_three_year_shift_near_the_end_is_not_left_out() -> None:
    """Three yearly values are over the limit too."""
    q = pl.Series("q", _noise(random.Random(1), step=2.0, last=(8, 8, 8)))
    assert SNHTTest().detect_past_edges(q, _YEARS) == SNHTTest().detect(q, _YEARS)


# ── run() and normalize() ────────────────────────────────────────────────────

_LONG = list(range(1960, 2020))


def _network(seed: int, steps: dict[int, float], outliers: float = 8.0) -> rucola.Rucola:
    """Five stations; A is raised by *steps* before those years and in its last two years."""
    rng = random.Random(seed)
    climate = [rng.gauss(0, 1) for _ in _LONG]
    rows = []
    for station in "ABCDE":
        values = [10 + c + rng.gauss(0, 0.3) for c in climate]
        if station == "A":
            values = [
                v + sum(step for break_year, step in steps.items() if year < break_year)
                for v, year in zip(values, _LONG, strict=True)
            ]
            values[-2] += outliers
            values[-1] += outliers
        rows += [(station, date(year, 1, 1), v) for year, v in zip(_LONG, values, strict=True)]
    values_df = pl.DataFrame(rows, schema=["station_id", "date", "value"], orient="row")
    stations = pl.DataFrame({"station_id": list("ABCDE"), "latitude": [51.0] * 5, "longitude": [13.0] * 5})
    return rucola.Rucola.from_polars(values_df, stations)


def _config(test: HomogenizationTest | None = None) -> rucola.RunConfig:
    return rucola.RunConfig(mode="difference", tests=[test or SNHTTest()])


def test_run_corrects_a_break_behind_two_outliers() -> None:
    """The break is found, and the step size does not contain the outliers."""
    result = _network(2, {1990: 1.5}).run(_config())

    det = result.station_detections["A"]
    assert [c.break_year for c in det.corrections] == [1990]
    # With the two values of +8 the mean after the break would be 0.5 higher
    assert det.corrections[0].factor == pytest.approx(-1.5, abs=0.25)
    assert result.normalize().station_results["A"].group == det.group


@pytest.fixture(scope="module")
def double_break() -> rucola.DetectionResult:
    """Two breaks and two outliers, so that both passes of step 6 look past the end."""
    return _network(6, {1980: 1.5, 2000: 1.5}).run(_config())


def test_step_6_factors_leave_out_what_the_tests_left_out(double_break: rucola.DetectionResult) -> None:
    """Passes 6a and 6b each estimate the step without the two outliers."""
    det = double_break.station_detections["A"]
    records = [det.detections_by_step[61], det.detections_by_step[62]]
    assert [c.break_year for c in det.corrections] == [2000, 1980]
    for record in records:
        assert record.q_series is not None
        assert record.break_year is not None
        q = pl.Series("q", record.q_series, dtype=pl.Float64)
        masked = supported_values(q, det.years, record.test_results, record.break_year)
        assert masked.drop_nulls().len() == q.drop_nulls().len() - 2
        assert record.factor == compute_correction_factor(masked, det.years, record.break_year, "difference")
        assert record.factor == pytest.approx(-1.5, abs=0.25)


def test_normalize_keeps_run_and_does_not_bring_the_outliers_back(double_break: rucola.DetectionResult) -> None:
    """A factor estimated again leaves out the same values."""
    det = double_break.station_detections["A"]
    default = double_break.normalize().station_results["A"]
    assert default.annual_corrected.to_list() == det.annual_corrected.to_list()

    # Without the later break, the factor of the earlier one is estimated again
    config = rucola.NormalizationConfig(predicate=rucola.YearBetween(max=1990))
    (correction,) = double_break.normalize(config).station_results["A"].corrections
    record = det.detections_by_step[62]
    assert record.q_series is not None
    # The stored Q-series has the later break removed: put it back
    later = next(c.factor for c in det.corrections if c.break_year == 2000)
    values = record.q_series
    q = pl.Series(
        "q", [v - later if v is not None and year < 2000 else v for v, year in zip(values, _LONG, strict=True)]
    )
    masked = supported_values(q, det.years, record.test_results, 1980)
    assert correction.break_year == 1980
    assert correction.factor == pytest.approx(compute_correction_factor(masked, det.years, 1980, "difference"))
    assert correction.factor != pytest.approx(compute_correction_factor(q, det.years, 1980, "difference"))


class _Marked(SNHTTest):
    """Names the results that came through detect_past_edges."""

    def detect_past_edges(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        return replace(super().detect_past_edges(q_series, years), test_name="past_edges")


def test_every_step_of_run_looks_past_the_ends() -> None:
    """Steps 1 to 6, including the re-test of 6c."""
    det = _network(6, {1980: 1.5, 2000: 1.5}).run(_config(_Marked())).station_detections["A"]
    assert {1, 2, 4, 61, 62, 63} <= set(det.detections_by_step)
    assert {r.test_name for record in det.detections_by_step.values() for r in record.test_results} == {"past_edges"}


def _result(start: int, end: int, *, break_year: int = 2005, significant: bool = True) -> TestResult:
    return TestResult("a", significant, break_year, 2.0, 1.0, end - start + 1, start, end)


def _years_used(results: list[TestResult], values: list[float | None] | None = None) -> list[int]:
    years = pl.Series("year", list(range(2000, 2010)))
    q = pl.Series("q", values or [float(i) for i in range(10)], dtype=pl.Float64)
    used = supported_values(q, years, results, 2005)
    return [y for y, v in zip(years, used, strict=True) if v is not None]


_ALL_YEARS = list(range(2000, 2010))


def test_supported_values_uses_every_significant_result() -> None:
    """Also one with another break year, but no insignificant one."""
    whole = _result(2000, 2009)
    assert _years_used([whole, _result(2000, 2007, break_year=2003)]) == list(range(2000, 2008))
    assert _years_used([whole, _result(2002, 2009, significant=False)]) == _ALL_YEARS


def test_what_one_result_left_out_stays_out() -> None:
    """Neither a result on the whole series nor one shortened at the other end brings values back."""
    whole = _result(2000, 2009)
    assert _years_used([whole, _result(2000, 2007)]) == list(range(2000, 2008))
    assert _years_used([_result(2000, 2007), whole]) == list(range(2000, 2008))
    assert _years_used([_result(2002, 2009), _result(2000, 2007), whole]) == list(range(2002, 2008))


@pytest.mark.parametrize(
    "results",
    [
        [_result(2000, 2004), _result(2000, 2009)],  # nothing from the break on
        [_result(2005, 2009), _result(2000, 2009)],  # nothing before it
        [_result(2000, 2003), _result(2007, 2009)],  # nothing in common
    ],
)
def test_all_values_are_used_if_one_side_would_be_empty(results: list[TestResult]) -> None:
    """A test that covers one side only must not turn the factor neutral."""
    assert _years_used(results) == _ALL_YEARS


@pytest.mark.parametrize("order", [1, -1])
def test_a_result_without_both_sides_does_not_bring_left_out_values_back(order: int) -> None:
    """It is ignored, wherever it stands among the results, and the others still count."""
    results = [
        _result(2002, 2009),
        _result(2000, 2004, break_year=2002),  # nothing from 2005 on
        _result(2000, 2007, break_year=2006),
    ]
    assert _years_used(results[::order]) == list(range(2002, 2008))


def test_missing_values_do_not_count_as_a_side() -> None:
    """The only values from the break on that both results cover are missing."""
    values = [None if year in (2005, 2006) else 1.0 for year in _ALL_YEARS]
    used = _years_used([_result(2000, 2006), _result(2000, 2009)], values)
    assert used == [year for year in _ALL_YEARS if year not in (2005, 2006)]


def test_one_shortened_result_keeps_the_outliers_out_of_the_factor() -> None:
    """SNHT finds the break without the two outliers, Buishand on the whole series."""
    config = rucola.RunConfig(mode="difference", tests=[SNHTTest(), BuishandTest()])
    det = _network(1, {1990: 1.5}).run(config).station_detections["A"]

    (correction,) = det.corrections
    results = det.detections_by_step[2].test_results
    assert [(r.break_year, r.n_years) for r in results] == [(1990, len(_LONG) - 2), (1990, len(_LONG))]
    assert correction.factor == pytest.approx(-1.5, abs=0.25)


@pytest.mark.parametrize(
    ("network", "outliers", "station"),
    [
        # Buishand: 1987, Easterling-Peterson without 1961 and 1962: 1985
        (11, {("S07", 2019): -5.0, ("S08", 1962): -8.0, ("S09", 1962): 5.0}, "S09"),
        # Buishand: 1996, Easterling-Peterson without 1961: 2010
        (83, {("S08", 1962): -8.0, ("S09", 1961): 5.0, ("S00", 1962): -5.0}, "S09"),
    ],
)
def test_what_a_test_with_another_break_year_left_out_stays_out(
    network: int, outliers: dict[tuple[str, int], float], station: str
) -> None:
    """The year is that of the test on the whole series, the step is estimated without the outliers."""
    simulated = make_network(f"e/{network}", "difference", NetworkConfig(share_broken=0.8, share_two=0.3))
    simulated = replace(
        simulated,
        observed={s: {y: v + outliers.get((s, y), 0.0) for y, v in x.items()} for s, x in simulated.observed.items()},
    )
    config = rucola.RunConfig(mode="difference", tests=[BuishandTest(), EasterlingPetersonTest()])
    detection = rucola.Rucola.from_polars(simulated.values(), simulated.stations()).run(config)

    det = detection.station_detections[station]
    record = det.detections_by_step[2]
    used, other = record.test_results
    assert record.was_applied
    assert record.break_year == used.break_year != other.break_year
    assert other.segment_start > used.segment_start

    assert record.q_series is not None
    q = [v if y >= other.segment_start else None for v, y in zip(record.q_series, det.years, strict=True)]
    expected = compute_correction_factor(pl.Series("q", q, dtype=pl.Float64), det.years, used.break_year, "difference")
    assert record.factor == pytest.approx(expected)

    loaded = rucola.DetectionResult.from_dict(json.loads(json.dumps(detection.to_dict())))
    for result in (detection.normalize(), loaded.normalize()):
        assert result.station_results[station].annual_corrected.to_list() == det.annual_corrected.to_list()
