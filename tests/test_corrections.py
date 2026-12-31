"""Tests for how normalize() replays run(), group labels, p-values and saved results."""

# ruff: noqa: PLR2004  # years and factors are the data of these tests
from __future__ import annotations

import dataclasses
import json
import math
import random
import warnings
from datetime import date
from typing import TYPE_CHECKING

import polars as pl
import pytest

import rucola
from rucola._algorithms import NeighborInfo, compute_correction_factor
from rucola._homogeneity import HomogenizationTest, TestResult
from rucola._results import (
    CorrectionRecord,
    DetectionRecord,
    DetectionResult,
    HomogenizationResult,
    StationDetection,
    StationResult,
)
from rucola._significance import strongest

if TYPE_CHECKING:
    from pathlib import Path

    from rucola._normalization import BreakInfo
    from rucola._significance import RankBy

pytestmark = pytest.mark.unit

_YEARS = list(range(1951, 2011))


def _tr(year: int, stat: float = 20.0, name: str = "snht") -> TestResult:
    return TestResult(
        test_name=name,
        is_significant=True,
        break_year=year,
        test_statistic=stat,
        critical_value=10.0,
        n_years=len(_YEARS),
        segment_start=_YEARS[0],
        segment_end=_YEARS[-1],
    )


def _mean_step(q: list[float | None], year: int) -> float:
    before = [v for v, y in zip(q, _YEARS, strict=True) if y < year and v is not None]
    after = [v for v, y in zip(q, _YEARS, strict=True) if y >= year and v is not None]
    return sum(after) / len(after) - sum(before) / len(before)


def _two_breaks(second_stat: float = 40.0) -> DetectionResult:
    """Build what run() stores for two breaks, the second estimated on the series corrected for the first."""
    q1: list[float | None] = [(3.0 if y < 1970 else 0.0) + (1.0 if y < 1990 else 0.0) for y in _YEARS]
    f1 = _mean_step(q1, 1970)
    q2: list[float | None] = [v + f1 if y < 1970 and v is not None else v for v, y in zip(q1, _YEARS, strict=True)]
    f2 = _mean_step(q2, 1990)
    records = {
        1: DetectionRecord(1, 1970, f1, [_tr(1970)], was_applied=True, q_series=q1),
        4: DetectionRecord(4, 1990, f2, [_tr(1990, second_stat)], was_applied=True, q_series=q2),
    }
    original = pl.Series("S1", [10.0 - (v or 0.0) for v in q1])
    corrected = [v + (f1 if y < 1970 else 0) + (f2 if y < 1990 else 0) for v, y in zip(original, _YEARS, strict=True)]
    det = StationDetection(
        station_id="S1",
        group="HC5",
        annual_original=original,
        annual_corrected=pl.Series("S1", corrected),
        years=pl.Series("year", _YEARS),
        detections_by_step=records,
        corrections=[CorrectionRecord(1, 1970, f1), CorrectionRecord(4, 1990, f2)],
    )
    return DetectionResult({"S1": det}, parameter="p", mode="difference")


def _network(seed: int, stations: int = 10) -> rucola.Rucola:
    """Build a network in which half of the stations have one or two breaks."""
    rng = random.Random(seed)
    regional = {y: rng.gauss(0, 1) for y in _YEARS}
    rows = []
    for i in range(stations):
        breaks = []
        if i < stations // 2:
            years = sorted(rng.sample(range(1961, 2000), 2))
            breaks = [(b, rng.choice([-0.9, 0.9])) for b in years[: 2 if i < 3 else 1]]
        for y in _YEARS:
            value = 10 + regional[y] + rng.gauss(0, 0.4) + sum(d for b, d in breaks if y < b)
            rows.append({"station_id": f"S{i}", "date": date(y, 1, 1), "value": value})
    ids = [f"S{i}" for i in range(stations)]
    meta = pl.DataFrame({"station_id": ids, "latitude": [50 + i / 100 for i in range(stations)], "longitude": 10.0})
    return rucola.Rucola.from_polars(pl.DataFrame(rows), meta)


@pytest.fixture(scope="module")
def detections() -> list[DetectionResult]:
    """Multi-test runs over several networks."""
    tests: list[HomogenizationTest] = [rucola.SNHTTest(), rucola.BuishandTest(), rucola.PettittTest()]
    return [_network(seed).run(rucola.RunConfig(mode="difference", tests=tests)) for seed in range(12)]


# ── normalize() replays run() ────────────────────────────────────────────────


def test_default_normalize_reproduces_run(detections: list[DetectionResult]) -> None:
    """Same corrections, steps, values and labels, also for stations with more than two breaks."""
    most = 0
    for detection in detections:
        result = detection.normalize()
        for sid, det in detection.station_detections.items():
            station = result.station_results[sid]
            assert station.corrections == sorted(det.corrections, key=lambda c: c.break_year)
            assert station.annual_corrected.to_list() == det.annual_corrected.to_list()
            assert station.group == det.group
            most = max(most, len(det.corrections))
    assert most == 2  # never more than two corrections


def test_corrected_station_is_not_labelled_uncorrected(detections: list[DetectionResult]) -> None:
    """H4 means homogeneous without correction."""
    dets = [d for detection in detections for d in detection.station_detections.values()]
    assert [d for d in dets if d.group in ("H1", "H2", "H4") and d.corrections] == []
    assert any(d.group == "HC4" and {c.step for c in d.corrections} <= {1, 2} for d in dets)


def test_factor_is_re_estimated_without_a_rejected_break() -> None:
    """Without the 1970 correction, the 1990 step is measured on the series that still has the 1970 break."""
    detection = _two_breaks()
    result = detection.normalize(rucola.NormalizationConfig(predicate=rucola.StepIn({4})))
    q1 = detection.station_detections["S1"].detections_by_step[1].q_series
    assert q1 is not None

    (correction,) = result.station_results["S1"].corrections

    assert (correction.step, correction.break_year) == (4, 1990)
    assert correction.factor == pytest.approx(_mean_step(q1, 1990))
    assert correction.factor != pytest.approx(detection.station_detections["S1"].corrections[1].factor)


def test_ratio_factor_is_re_estimated_without_a_rejected_break() -> None:
    """In ratio mode the earlier factor is divided out of the Q-series."""
    step = [(0.5 if y < 1970 else 1.0) * (0.8 if y < 1990 else 1.0) for y in _YEARS]
    q1: list[float | None] = list(step)
    q2: list[float | None] = [v * 2.0 if y < 1970 else v for v, y in zip(step, _YEARS, strict=True)]
    detection = _two_breaks()
    det = detection.station_detections["S1"]
    det.detections_by_step = {
        1: DetectionRecord(1, 1970, 2.0, [_tr(1970)], was_applied=True, q_series=q1),
        4: DetectionRecord(4, 1990, 1.25, [_tr(1990)], was_applied=True, q_series=q2),
    }
    detection.mode = "ratio"

    result = detection.normalize(rucola.NormalizationConfig(predicate=rucola.StepIn({4})))

    after = [v for v, y in zip(step, _YEARS, strict=True) if y >= 1990]
    before = [v for v, y in zip(step, _YEARS, strict=True) if y < 1990]
    expected = (sum(after) / len(after)) / (sum(before) / len(before))
    assert result.station_results["S1"].corrections[0].factor == pytest.approx(expected)


@pytest.mark.parametrize(("second_stat", "kept"), [(40.0, 1990), (11.0, 1970)])
def test_cap_keeps_the_strongest_break(second_stat: float, kept: int) -> None:
    """With a cap the stronger break stays, also when it is the later one."""
    result = _two_breaks(second_stat).normalize(rucola.NormalizationConfig(max_corrections_per_station=1))
    assert result.station_results["S1"].break_years == [kept]


def test_break_that_run_did_not_apply_is_not_a_correction() -> None:
    """No neutral factors, also with a more lenient consensus."""
    detection = _two_breaks()
    record = detection.station_detections["S1"].detections_by_step[4]
    record.was_applied, record.factor, record.q_series = False, 0.0, None
    detection.station_detections["S1"].corrections.pop()

    result = detection.normalize(rucola.NormalizationConfig(consensus="any"))

    assert result.station_results["S1"].break_years == [1970]


def test_break_year_stays_with_its_factor() -> None:
    """Tests agreeing within the window do not move the break to their median year."""
    detection = _two_breaks()
    det = detection.station_detections["S1"]
    det.detections_by_step[1].test_results.append(_tr(1972, 15.0, "buishand"))

    result = detection.normalize()

    assert result.station_results["S1"].corrections[0] == det.corrections[0]


def test_stricter_edge_guard_moves_the_break_and_its_factor() -> None:
    """If the filters exclude run()'s year, the factor is that of the new year."""
    detection = _two_breaks()
    det = detection.station_detections["S1"]
    record = det.detections_by_step[1]
    record.test_results = [_tr(1958, 40.0), _tr(1970, 15.0, "buishand")]
    assert record.q_series is not None
    record.break_year, record.factor = 1958, _mean_step(record.q_series, 1958)
    det.corrections[0] = CorrectionRecord(1, 1958, record.factor)

    result = detection.normalize(rucola.NormalizationConfig(min_years_from_end=10))

    correction = result.station_results["S1"].corrections[0]
    assert correction.break_year == 1970
    assert correction.factor == pytest.approx(_mean_step(record.q_series, 1970))
    # run() never tested the series with the break at 1970
    assert result.station_results["S1"].group == "UNVERIFIED"


# ── overrides ────────────────────────────────────────────────────────────────


def test_negative_cap_raises() -> None:
    """There is no such number of corrections."""
    with pytest.raises(ValueError, match="max_corrections_per_station"):
        _two_breaks().normalize(rucola.NormalizationConfig(max_corrections_per_station=-1))


def test_every_override_is_applied() -> None:
    """The cap does not apply to overrides."""
    overrides = [(1960, 0.1), (1975, 0.2), (1995, 0.3)]
    config = rucola.NormalizationConfig(overrides={"S1": overrides}, max_corrections_per_station=1)

    station = _two_breaks().normalize(config).station_results["S1"]

    assert [(c.step, c.break_year, c.factor) for c in station.corrections] == [(0, y, f) for y, f in overrides]


def test_override_for_an_unknown_station_warns() -> None:
    """An override is not ignored silently."""
    with pytest.warns(UserWarning, match="S9"):
        _two_breaks().normalize(rucola.NormalizationConfig(overrides={"S9": [(1975, 1.0)]}))


# ── group labels ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("config", "group"),
    [
        (rucola.NormalizationConfig(), "HC5"),
        (rucola.NormalizationConfig(predicate=rucola.StepIn(set())), "I4"),
        (rucola.NormalizationConfig(predicate=rucola.StepIn({4})), "IC5"),
        (rucola.NormalizationConfig(overrides={"S1": [(1975, 0.2)]}), "UNVERIFIED"),
        (rucola.NormalizationConfig(overrides={"S1": []}), "UNVERIFIED"),
    ],
)
def test_label_follows_the_applied_corrections(config: rucola.NormalizationConfig, group: str) -> None:
    """Only the series that run() tested keeps its label."""
    station = _two_breaks().normalize(config).station_results["S1"]
    assert station.group == group
    assert station.is_homogeneous == group.startswith("H")


# ── step 6b ──────────────────────────────────────────────────────────────────


def _random_network(seed: int) -> rucola.Rucola:
    """Build a small network in which some stations have two large breaks."""
    rng = random.Random(seed)
    n, years = rng.randrange(5, 9), range(1961, 2011)
    regional = {y: rng.gauss(0, 1) for y in years}
    rows = []
    for i in range(n):
        noise = rng.choice([0.3, 0.6, 0.9])
        count = rng.choice([0, 0, 0, 2])
        breaks = [(rng.randrange(1970, 2000), rng.choice([-3, -2, 2, 3])) for _ in range(count)]
        for y in years:
            value = round(10 + regional[y] + rng.gauss(0, noise) + sum(d for b, d in breaks if y < b), 2)
            rows.append({"station_id": f"S{i}", "date": date(y, 1, 1), "value": value})
    ids = [f"S{i}" for i in range(n)]
    meta = pl.DataFrame({"station_id": ids, "latitude": [50 + i * 0.01 for i in range(n)], "longitude": 10.0})
    return rucola.Rucola.from_polars(pl.DataFrame(rows), meta)


def test_step_6b_uses_correlations_of_the_corrected_series() -> None:
    """With correlations from before 6a, S0 gets its first break at 1975."""
    result = _random_network(84).run(rucola.RunConfig(mode="difference"))

    last = result.station_detections["S0"].corrections[-1]
    assert last.break_year == 1974
    assert last.factor == pytest.approx(2.8478, abs=1e-4)


# ── the procedure of the paper ───────────────────────────────────────────────


def test_no_series_is_corrected_twice_before_step_6(detections: list[DetectionResult]) -> None:
    """Each group label says which corrections the series carries."""
    expected = {
        "H4": [[]],
        "HC4": [[2]],
        "HC5": [[4]],
        "IC4": [[2]],
        "IC5": [[4]],
        "HCC6": [[6, 6]],
        "ICC6": [[6, 6]],
    }
    seen = set()
    for detection in detections:
        for det in detection.station_detections.values():
            assert [c.step for c in det.corrections] in expected[det.group], (det.group, det.corrections)
            seen.add(det.group)
    assert {"H4", "HC4", "HCC6"} <= seen


@pytest.mark.parametrize(
    ("steps", "expected"),
    [([2], 4), ([4], 3), ([6, 6], 1), ([], 1), ([0], 1)],
)
def test_summary_counts_the_neighbors_behind_the_last_correction(steps: list[int], expected: int) -> None:
    """A discarded step 6 does not say how many stations a correction rests on."""
    neighbors = {
        step: [NeighborInfo(f"N{i}", None, 0.9, 0.81) for i in range(count)]
        for step, count in ((2, 4), (4, 3), (61, 2), (62, 1))
    }
    values = pl.Series("S1", [1.0] * len(_YEARS))
    station = StationResult(
        station_id="S1",
        group="IC4",
        corrections=[CorrectionRecord(step, 1980, 1.0) for step in steps],
        neighbors_by_step=neighbors,
        annual_original=values,
        annual_corrected=values,
        years=pl.Series("year", _YEARS),
    )

    summary = HomogenizationResult({"S1": station}, parameter="p").summary

    assert summary["n_neighbors"].to_list() == [expected]


# ── p-values, ranking and break-year window ──────────────────────────────────


@pytest.mark.parametrize(
    "test", [rucola.SNHTTest(), rucola.WorsleyTest(), rucola.EasterlingPetersonTest(), rucola.BuishandTest()]
)
def test_p_values_match_their_level_without_a_break(test: HomogenizationTest) -> None:
    """About 10 % of homogeneous series have p <= 0.1."""
    rng = random.Random(5)
    years = pl.Series("year", _YEARS)
    ps = [rucola.p_value(test.detect(pl.Series("q", [rng.gauss(0, 1) for _ in _YEARS]), years)) for _ in range(1000)]
    assert sum(p is not None and p <= 0.1 for p in ps) / len(ps) == pytest.approx(0.1, abs=0.025)


def test_stronger_break_has_a_smaller_p_value() -> None:
    """p-values order breaks by size."""
    rng = random.Random(6)
    years = pl.Series("year", _YEARS)
    noise = [rng.gauss(0, 1) for _ in _YEARS]
    for test in (rucola.SNHTTest(), rucola.BuishandTest(), rucola.PettittTest(), rucola.EasterlingPetersonTest()):
        weak, strong = (
            rucola.p_value(
                test.detect(
                    pl.Series("q", [v + (s if y < 1980 else 0) for v, y in zip(noise, _YEARS, strict=True)]), years
                )
            )
            for s in (0.5, 3.0)
        )
        assert weak is not None
        assert strong is not None
        assert 0 <= strong < weak <= 1, test.name


def test_stars_and_custom_tests_have_no_p_value() -> None:
    """Without a known distribution there is no p-value."""
    assert rucola.p_value(_tr(1980, name="stars")) is None
    assert rucola.p_value(_tr(1980, name="mine")) is None


class _Fixed(HomogenizationTest):
    """Reports the same break for every series."""

    def __init__(self, name: str, year: int, stat: float, critical_value: float = 10.0) -> None:
        super().__init__()
        self._result = (name, year, stat, critical_value)

    @property
    def name(self) -> str:
        return self._result[0]

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:  # noqa: ARG002
        name, year, stat, critical_value = self._result
        result = _tr(year, stat, name)
        result.critical_value = critical_value
        return result


@pytest.mark.parametrize(("window", "corrects"), [(None, True), (30, True), (2, False)])
def test_break_year_window_of_the_detection_consensus(window: int | None, *, corrects: bool) -> None:
    """Two tests 30 years apart do not agree within a narrower window."""
    tests: list[HomogenizationTest] = [_Fixed("a", 1970, 20.0), _Fixed("b", 2000, 20.0)]
    config = rucola.RunConfig(tests=tests, mode="difference", break_window_years=window)

    detection = _network(1).run(config)

    assert any(d.corrections for d in detection.station_detections.values()) == corrects


def test_break_year_comes_from_the_largest_agreeing_group() -> None:
    """An outlying year is ignored, whatever its signal."""
    tests: list[HomogenizationTest] = [_Fixed("a", 1970, 90.0), _Fixed("b", 2000, 20.0), _Fixed("c", 2001, 30.0)]
    config = rucola.RunConfig(tests=tests, mode="difference", break_window_years=2)

    detection = _network(1).run(config)

    assert detection.station_detections["S9"].detections_by_step[1].break_year == 2001


@pytest.mark.parametrize(("rank_by", "year"), [("relative_signal", 1970), ("p_value", 2000)])
def test_rank_by_chooses_the_break_year(rank_by: RankBy, year: int) -> None:
    """SNHT has the larger relative signal here, Pettitt the smaller p-value."""
    tests: list[HomogenizationTest] = [_Fixed("snht", 1970, 25.0), _Fixed("pettitt", 2000, 800.0, critical_value=400.0)]
    snht_p, pettitt_p = (rucola.p_value(t.detect(pl.Series("q", []), pl.Series("year", []))) for t in tests)
    assert snht_p is not None
    assert pettitt_p is not None
    assert pettitt_p < snht_p
    config = rucola.RunConfig(tests=tests, mode="difference", rank_by=rank_by)

    detection = _network(1).run(config)

    assert detection.station_detections["S9"].detections_by_step[1].break_year == year


@pytest.mark.parametrize(("option", "value"), [("rank_by", "signal"), ("break_window_years", -1)])
def test_invalid_consensus_options_raise(option: str, value: object) -> None:
    """Misspelled or negative options are rejected."""
    config = rucola.RunConfig()
    setattr(config, option, value)
    with pytest.raises(ValueError, match=option):
        _network(1).run(config)


# ── reproducibility ──────────────────────────────────────────────────────────


def test_run_config_round_trip() -> None:
    """Settings and tests survive JSON; callbacks are left out."""
    config = rucola.RunConfig(
        tests=[rucola.StarsTest(l=12, alpha=0.1), rucola.SNHTTest(min_relative_signal=1.2)],
        mode="difference",
        max_distance_km=80,
        station_ids=["S1"],
        break_window_years=3,
        rank_by="p_value",
        on_step=print,
    )

    loaded = rucola.RunConfig.from_dict(json.loads(json.dumps(config.to_dict())))

    assert loaded.to_dict() == config.to_dict()
    assert repr(loaded.tests) == repr(config.tests)
    assert rucola.RunConfig.from_dict(rucola.RunConfig().to_dict()).to_dict()["tests"][0]["class"] == "SNHTTest"


def test_custom_test_is_recorded_but_cannot_be_rebuilt() -> None:
    """Only built-in tests can be loaded."""
    d = rucola.RunConfig(tests=[_Fixed("a", 1970, 20.0)]).to_dict()
    assert d["tests"][0]["class"] == "_Fixed"
    with pytest.raises(ValueError, match="_Fixed"):
        rucola.RunConfig.from_dict(d)


def test_normalization_config_round_trip() -> None:
    """Including predicate and overrides."""
    config = rucola.NormalizationConfig(
        consensus="any",
        max_corrections_per_station=3,
        predicate=rucola.YearBetween(min=1960) & ~rucola.StationIn({"S9"}),
        overrides={"S1": [(1975, 0.2)]},
    )

    assert rucola.NormalizationConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config


@pytest.mark.parametrize("cls", [rucola.RunConfig, rucola.NormalizationConfig])
def test_unknown_config_key_raises(cls: type[rucola.RunConfig | rucola.NormalizationConfig]) -> None:
    """A setting is not dropped silently."""
    with pytest.raises(ValueError, match="surprise"):
        cls.from_dict({"surprise": 1})


def test_results_carry_their_settings_through_json(tmp_path: Path) -> None:
    """Configs, versions and Q-series survive both result files."""
    detection = _network(2).run(rucola.RunConfig(mode="difference"))
    detection.to_json(tmp_path / "d.json")
    loaded = rucola.DetectionResult.from_json(tmp_path / "d.json")
    config = rucola.NormalizationConfig(predicate=rucola.StepIn({1}))
    result = loaded.normalize(config)
    result.to_json(tmp_path / "h.json")
    reloaded = rucola.HomogenizationResult.from_json(tmp_path / "h.json")

    assert loaded == detection
    assert reloaded == result
    assert detection.rucola_version is not None
    assert reloaded.run_rucola_version == detection.rucola_version
    assert rucola.RunConfig.from_dict(reloaded.run_config or {}).mode == "difference"
    assert rucola.NormalizationConfig.from_dict(reloaded.normalization_config or {}) == config
    # Normalizing the loaded detection gives what normalizing the original gives
    assert detection.normalize(config) == result


def test_corrections_table_does_not_round() -> None:
    """Factors are returned as applied."""
    config = rucola.NormalizationConfig(overrides={"S1": [(1975, 0.123456789)]})
    assert _two_breaks().normalize(config).corrections["factor"].to_list() == [0.123456789]


def _as_saved_by_0_1_0(detection: DetectionResult) -> dict:
    d = detection.to_dict()
    del d["run_config"], d["rucola_version"]
    for station in d["station_detections"].values():
        for record in station["detections_by_step"].values():
            del record["q_series"]
    return d


def test_results_saved_by_0_1_0_still_load() -> None:
    """Without the new keys, normalize() still reproduces run()."""
    loaded = DetectionResult.from_dict(_as_saved_by_0_1_0(_two_breaks()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = loaded.normalize()

    assert loaded.run_config is None
    assert result.station_results["S1"].break_years == [1970, 1990]


def test_missing_q_series_is_reported_when_a_factor_would_change() -> None:
    """Old results cannot be re-estimated."""
    loaded = DetectionResult.from_dict(_as_saved_by_0_1_0(_two_breaks()))
    stored = loaded.station_detections["S1"].detections_by_step[4].factor

    with pytest.warns(UserWarning, match="Q-series"):
        result = loaded.normalize(rucola.NormalizationConfig(predicate=rucola.StepIn({4})))

    assert result.station_results["S1"].corrections[0].factor == stored


@pytest.mark.parametrize("cls", [rucola.DetectionResult, rucola.HomogenizationResult])
def test_unknown_result_format_raises(cls: type[rucola.DetectionResult | rucola.HomogenizationResult]) -> None:
    """A newer format is not read as the current one."""
    detection = _two_breaks()
    result = detection if cls is rucola.DetectionResult else detection.normalize()
    d = result.to_dict()
    d["_version"] = 2
    with pytest.raises(ValueError, match="_version=2"):
        cls.from_dict(d)


def test_p_value_of_a_perfect_step_is_zero() -> None:
    """No division by zero at the limit."""
    years = pl.Series("year", _YEARS)
    q = pl.Series("q", [1.0 if y < 1980 else 0.0 for y in _YEARS])
    p = rucola.p_value(rucola.SNHTTest().detect(q, years))
    assert p is not None
    assert math.isclose(p, 0.0, abs_tol=1e-9)


def test_every_applied_break_stores_its_q_series() -> None:
    """Also both passes of step 6: the factor can be computed again from what is stored."""
    result = _random_network(1).run(rucola.RunConfig(mode="difference"))

    steps = set()
    for det in result.station_detections.values():
        for step, record in det.detections_by_step.items():
            if record.was_applied and record.break_year is not None:
                assert record.q_series is not None, step
                q = pl.Series("q", record.q_series, dtype=pl.Float64)
                assert compute_correction_factor(q, det.years, record.break_year, "difference") == record.factor
                steps.add(step)
    assert {61, 62} <= steps


def test_old_result_with_mislabelled_station_is_relabelled() -> None:
    """0.1.0 labelled a station corrected in step 1 that tested clean afterwards H4."""
    detection = DetectionResult.from_dict(_as_saved_by_0_1_0(_two_breaks()))
    detection.station_detections["S1"].group = "H4"

    assert detection.normalize().station_results["S1"].group == "HC4"


def test_break_of_an_old_result_is_rejected_rather_than_moved() -> None:
    """Without the Q-series there is no factor for another year."""
    detection = DetectionResult.from_dict(_as_saved_by_0_1_0(_two_breaks()))
    record = detection.station_detections["S1"].detections_by_step[1]
    record.test_results = [_tr(1958, 40.0), _tr(1970, 15.0, "buishand")]
    record.break_year = 1958  # inside the stricter edge zone

    with pytest.warns(UserWarning, match="Q-series"):  # for the later factor
        result = detection.normalize(rucola.NormalizationConfig(min_years_from_end=10))

    assert result.station_results["S1"].break_years == [1990]


def test_strongest_signal_consensus_needs_the_strongest_test_to_pass() -> None:
    """A significant test at run()'s year is not enough if the strongest one does not pass."""
    detection = _two_breaks()
    failing = _tr(1970, 90.0, "buishand")
    failing.is_significant = False
    detection.station_detections["S1"].detections_by_step[1].test_results.append(failing)

    result = detection.normalize(rucola.NormalizationConfig(consensus="strongest_signal"))

    assert result.station_results["S1"].break_years == [1990]


def test_window_is_the_whole_span_of_the_agreeing_years() -> None:
    """1970 and 1974 do not agree within 2 years, although both are within 2 of 1972."""
    tests: list[HomogenizationTest] = [_Fixed("a", 1970, 20.0), _Fixed("b", 1972, 30.0), _Fixed("c", 1974, 20.0)]
    config = rucola.RunConfig(tests=tests, mode="difference", break_window_years=2, run_consensus="unanimous")

    detection = _network(1).run(config)

    assert all(not d.corrections for d in detection.station_detections.values())


def test_pettitt_p_value_at_the_critical_value_is_alpha() -> None:
    """The approximation is two-sided: p = 2 exp(...)."""
    result = rucola.PettittTest().detect(pl.Series("q", [float(y % 7) for y in _YEARS]), pl.Series("year", _YEARS))
    result.test_statistic = result.critical_value

    assert rucola.p_value(result) == pytest.approx(0.05)


@pytest.mark.parametrize("value", [None, "five percent"])
def test_custom_test_with_unusual_attributes_runs(value: object) -> None:
    """Recording the settings must not fail after the computation."""
    test = _Fixed("a", 1970, 20.0)
    test.alpha = value  # ty: ignore[invalid-assignment]

    detection = _network(1).run(rucola.RunConfig(tests=[test], mode="difference"))

    assert detection.run_config is not None
    assert detection.run_config["tests"][0]["alpha"] == value
    json.dumps(detection.run_config)


def test_recording_settings_does_not_change_them() -> None:
    """NumPy numbers become plain ones; an infinite gap limit stays infinite."""
    d = rucola.RunConfig(max_gap_years=math.inf).to_dict()  # ty: ignore[invalid-argument-type]
    assert d["max_gap_years"] == math.inf


@pytest.mark.parametrize(
    "result",
    [
        _tr(1980, stat=0.0),
        dataclasses.replace(_tr(1980, stat=2.0), n_years=3),
        # a statistic far below the 5 % point of Buishand's table
        _tr(1980, stat=0.01, name="buishand"),
        # without the tested years, the distribution cannot be computed
        _tr(1980, stat=1.0, name="easterling_peterson"),
    ],
    ids=["no signal", "too few years", "weak Buishand signal", "no tested years"],
)
def test_no_evidence_gives_a_p_value_of_one(result: TestResult) -> None:
    """Such a result never outranks a real signal."""
    assert rucola.p_value(result) == 1.0
    assert strongest([result, _tr(1990)], rank_by="p_value").break_year == 1990


class _Since1980(rucola.BreakPredicate):
    """A user's predicate that cannot be saved."""

    def __call__(self, info: BreakInfo) -> bool:
        return info.break_year >= 1980

    def to_dict(self) -> dict:
        msg = "not serialisable"
        raise NotImplementedError(msg)


def test_predicate_that_cannot_be_saved_still_applies() -> None:
    """The result is computed; only the settings are missing from it, with a warning."""
    with pytest.warns(UserWarning, match="not serialisable"):
        result = _two_breaks().normalize(rucola.NormalizationConfig(predicate=_Since1980()))

    assert result.normalization_config is None
    assert [c.break_year for c in result.station_results["S1"].corrections] == [1990]
    json.dumps(result.to_dict())


def test_untestable_station_keeps_its_label_when_a_break_is_rejected() -> None:
    """Rejecting a correction does not make an untested station homogeneous."""
    detection = _two_breaks()
    detection.station_detections["S1"].group = "UNTESTABLE"

    result = detection.normalize(rucola.NormalizationConfig(predicate=rucola.YearBetween(min=2500)))

    assert result.station_results["S1"].corrections == []
    assert result.station_results["S1"].group == "UNTESTABLE"


def test_summary_without_recorded_neighbors_counts_none() -> None:
    """Results of stations that were never compared have no neighbors to count."""
    result = _two_breaks().normalize()

    assert result.summary["n_neighbors"].to_list() == [0]


def test_boolean_settings_stay_boolean() -> None:
    """A flag of a custom test is not recorded as a number."""
    test = _Fixed("a", 1970, 20.0)
    test.alpha = True

    assert rucola.RunConfig(tests=[test]).to_dict()["tests"][0]["alpha"] is True
