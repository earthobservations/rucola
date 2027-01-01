"""Tests for choosing and using reference stations."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from datetime import date
from typing import TYPE_CHECKING, Any
from unittest.mock import ANY

import polars as pl
import pytest

import rucola
from rucola._algorithms import (
    CorrectionMode,
    CorrelationMethod,
    NeighborInfo,
    build_correlation_cache,
    build_distance_cache,
    build_reference_series,
    compute_q_series,
    select_neighbors,
)
from rucola._homogeneity import TestResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

pytestmark = pytest.mark.unit

Series = dict[int, float]

_YEARS = range(1950, 2011)
_LONG_YEARS = range(1700, 2000)  # more than 128 values
_HUMP = range(1968, 1984)  # years in which station Y of the lonely pair is level
_BREAK_YEAR = 1980
_MISSING_YEAR = 1977
_FIRST_COMMON_YEAR = 1953
_SHARE_MISSING = 0.1
_HIGH_CORRELATION = 0.7
_MIN_NEIGHBORS = 4
_SPY_OVERLAP = 7
_OVERLAP = 15
_STEP_3, _STEP_4, _STEP_6A, _STEP_6B = 3, 4, 61, 62  # keys of neighbors_by_step
_STEP_6C = 63  # key of the re-test in detections_by_step
_EARLIER, _LATER = 1970, 1990  # two breaks of a scripted station


def _rucola(series: dict[str, Series]) -> rucola.Rucola:
    values = pl.DataFrame(
        [{"station_id": s, "date": date(y, 1, 1), "value": v} for s, data in series.items() for y, v in data.items()]
    )
    stations = pl.DataFrame(
        {"station_id": list(series), "latitude": [50.0 + i / 100 for i in range(len(series))], "longitude": 10.0}
    )
    return rucola.Rucola.from_polars(values, stations)


def _wide(series: dict[str, Series], years: list[int] | None = None) -> pl.DataFrame:
    years = years or sorted({y for data in series.values() for y in data})
    return pl.DataFrame(
        {"year": years} | {sid: [data.get(y) for y in years] for sid, data in series.items()}, strict=False
    )


# ── neighbor levels (different record lengths) ──────────────────────────────


@pytest.mark.parametrize("cold_years", [range(1980, 2011), range(1950, 1981), [*range(1950, 1970), *range(1990, 2011)]])
def test_neighbor_with_other_climate_creates_no_breaks(cold_years: range | list[int]) -> None:
    """A colder neighbor that starts, ends or has a gap leaves homogeneous stations alone."""
    rng = random.Random(1)
    regional = {y: rng.gauss(0, 0.8) for y in _YEARS}
    series = {f"S{i}": {y: 9 + regional[y] + rng.gauss(0, 0.2) for y in _YEARS} for i in range(5)}
    series["M"] = {y: 1 + regional[y] + rng.gauss(0, 0.2) for y in cold_years}

    result = _rucola(series).run(rucola.RunConfig(mode="difference"))

    assert {sid: d.corrections for sid, d in result.station_detections.items()} == {sid: [] for sid in series}


# Records without a year common to all of them, linked in a chain
_CHAIN = {"A": range(1950, 1975), "B": range(1965, 1995), "C": range(1985, 2011), "D": range(2000, 2011)}


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_reference_follows_regional_signal_with_partial_records(mode: CorrectionMode) -> None:
    """Without noise, levels and a common trend are separated exactly, whatever years each neighbor covers."""
    rng = random.Random(2)
    regional = {y: 0.05 * (y - 1950) + rng.gauss(0, 1) for y in _YEARS}

    def station(level: float, years: range) -> Series:
        if mode == "ratio":
            return {y: level * (20 + regional[y]) for y in years}
        return {y: level + regional[y] for y in years}

    series = {sid: station(level, years) for level, (sid, years) in zip((9, 2, 6, 4), _CHAIN.items(), strict=True)}
    wide = _wide(series | {"X": station(7, _YEARS)})
    neighbors = [NeighborInfo(sid, None, 0.9, weight) for sid, weight in zip(series, (0.5, 0.9, 0.6, 0.8), strict=True)]

    reference = build_reference_series(wide, neighbors, mode)
    q = compute_q_series(wide["X"], reference, mode).to_list()

    assert q == pytest.approx([q[0]] * len(q))


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_reference_of_complete_records_is_unchanged(mode: CorrectionMode) -> None:
    """Neighbors covering the same years give the weighted mean of the paper."""
    wide = _wide({"A": {2000: 10.0, 2001: 14.0, 2002: 12.0}, "B": {2000: 1.0, 2001: 3.0, 2002: 8.0}})
    neighbors = [NeighborInfo("A", None, 0.9, 0.75), NeighborInfo("B", None, 0.9, 0.25)]
    a, b = (wide[c] / wide[c].mean() if mode == "ratio" else wide[c] for c in ("A", "B"))

    reference = build_reference_series(wide, neighbors, mode)

    assert reference.to_list() == pytest.approx((0.75 * a + 0.25 * b).to_list())


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_reference_of_records_without_overlap(mode: CorrectionMode) -> None:
    """Records with no year in common cannot be compared and keep their own levels."""
    wide = _wide({"A": {2000: 10.0, 2001: 14.0}, "B": {2002: 1.0, 2003: 3.0}})
    neighbors = [NeighborInfo("A", None, 0.9, 0.5), NeighborInfo("B", None, 0.9, 0.5)]

    reference = build_reference_series(wide, neighbors, mode).to_list()

    assert reference == pytest.approx([10 / 12, 14 / 12, 0.5, 1.5] if mode == "ratio" else [5.0, 9.0, 6.0, 8.0])


# ── station_ids ─────────────────────────────────────────────────────────────


def test_station_ids_give_the_result_of_the_full_run(rucola_instance: rucola.Rucola) -> None:
    """Reported stations are limited, references are not."""
    full = rucola_instance.run().station_detections
    subset = rucola_instance.run(rucola.RunConfig(station_ids=["S1"])).station_detections

    assert list(subset) == ["S1"]
    assert subset["S1"].corrections
    assert subset["S1"] == full["S1"]
    assert subset["S1"].neighbors_by_step == full["S1"].neighbors_by_step


def test_unknown_station_ids_raise(rucola_instance: rucola.Rucola) -> None:
    """A misspelled ID is an error rather than an empty result."""
    with pytest.raises(ValueError, match="nope"):
        rucola_instance.run(rucola.RunConfig(station_ids=["S1", "nope"]))


# ── untestable stations ─────────────────────────────────────────────────────


def _lonely_pair() -> dict[str, Series]:
    """Three stations of one region and a pair X, Y of another; Y has two breaks.

    X and Y only correlate with each other, at step 1.
    """
    rng = random.Random(0)
    years = range(1960, 2001)
    a = {y: rng.gauss(0, 1) for y in years}
    b = {y: rng.gauss(0, 1) for y in years}
    series = {f"H{i}": {y: 9 + a[y] + rng.gauss(0, 0.2) for y in years} for i in range(3)}
    series["Y"] = {y: 9 + b[y] + rng.gauss(0, 0.5) - (0 if y in _HUMP else 3) for y in years}
    series["X"] = {y: 9 + b[y] + rng.gauss(0, 0.5) for y in years}
    return series


def test_station_without_neighbors_at_a_later_step_is_untestable() -> None:
    """Being tested at steps 1 and 2 does not make a station homogeneous at step 4."""
    result = _rucola(_lonely_pair()).run(rucola.RunConfig(mode="difference"))
    x = result.station_detections["X"]

    assert sorted(x.neighbors_by_step) == [1, 2]
    assert x.group == "UNTESTABLE"

    normalized = result.normalize()
    assert not normalized.station_results["X"].is_homogeneous
    counts = dict(normalized.group_counts.rows())
    assert counts == {"H4": 3, "UNTESTABLE": 2}

    restored = rucola.DetectionResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert restored.station_detections["X"] == x


def test_too_short_q_series_is_untestable_and_no_reference() -> None:
    """Twelve common years cannot show a break at least seven years from both ends."""
    rng = random.Random(3)
    regional = {y: rng.gauss(0, 1) for y in _YEARS}
    series = {
        sid: {y: regional[y] + rng.gauss(0, 0.1) for y in _YEARS if y >= _FIRST_COMMON_YEAR} for sid in ("A", "B", "C")
    }
    series["short"] = {y: regional[y] + rng.gauss(0, 0.1) for y in range(1999, 2011)}
    series["short"] |= {y: rng.gauss(0, 1) for y in range(1950, 1953)}  # long enough to be processed
    config = rucola.RunConfig(mode="difference", tests=[rucola.SNHTTest(min_years_from_end=7)], min_series_years=15)

    result = _rucola(series).run(config).station_detections

    assert result["short"].neighbors_by_step == {}
    assert result["short"].group == "UNTESTABLE"
    # A reference at step 1 (all vs all), but not among the homogeneous ones afterwards
    for sid in ("A", "B", "C"):
        used = {step: [n.station_id for n in nbrs] for step, nbrs in result[sid].neighbors_by_step.items()}
        assert "short" in used.pop(1)
        assert used
        assert all("short" not in ids for ids in used.values())


def test_min_neighbors(rucola_instance: rucola.Rucola) -> None:
    """A station with fewer qualifying neighbors is not tested."""
    four = rucola_instance.run(
        rucola.RunConfig(min_neighbors=_MIN_NEIGHBORS, min_correlation=0.0, min_overlap_years=20)
    )
    five = rucola_instance.run(rucola.RunConfig(min_neighbors=5, min_correlation=0.0))

    assert all(len(n) >= _MIN_NEIGHBORS for d in four.station_detections.values() for n in d.neighbors_by_step.values())
    assert four.station_detections["S1"].neighbors_by_step
    assert {d.group for d in five.station_detections.values()} == {"UNTESTABLE"}


@pytest.mark.parametrize("method", ["raw", "first_difference"])
@pytest.mark.parametrize(("mode", "constants"), [("difference", (0.1, 1.1)), ("ratio", (0.1, 1.1)), ("ratio", (0, 0))])
def test_constant_stations_are_untestable(
    method: CorrelationMethod, mode: CorrectionMode, constants: tuple[float, float]
) -> None:
    """Two constant stations do not become each other's neighbor, nor that of another station."""
    rng = random.Random(7)
    regional = {y: 10 + rng.gauss(0, 1) for y in _YEARS}
    series = {f"S{i}": {y: v + rng.gauss(0, 0.2) for y, v in regional.items()} for i in range(3)}
    series |= {f"C{i}": dict.fromkeys(_YEARS, float(value)) for i, value in enumerate(constants)}

    result = _rucola(series).run(rucola.RunConfig(mode=mode, correlation_method=method)).station_detections

    for sid in ("C0", "C1"):
        assert result[sid].group == "UNTESTABLE"
        assert result[sid].neighbors_by_step == {}
    for sid in ("S0", "S1", "S2"):
        assert result[sid].neighbors_by_step
        assert not {n.station_id for nbrs in result[sid].neighbors_by_step.values() for n in nbrs} & {"C0", "C1"}


# ── neighbor selection options ──────────────────────────────────────────────


def test_first_differences_find_a_neighbor_despite_a_break() -> None:
    """A large break hides a good neighbor from the raw correlation, not from first differences."""
    rng = random.Random(4)
    regional = [rng.gauss(0, 1) for _ in _YEARS]
    series = {
        "A": dict(zip(_YEARS, regional, strict=True)),
        "B": {y: v + rng.gauss(0, 0.1) - (8 if y < _BREAK_YEAR else 0) for y, v in zip(_YEARS, regional, strict=True)},
    }
    wide = _wide(series)

    assert build_correlation_cache(wide)["A"]["B"] < rucola.RunConfig().min_correlation
    assert build_correlation_cache(wide, method="first_difference")["A"]["B"] > _HIGH_CORRELATION

    r = _rucola(series)
    raw = r.run(rucola.RunConfig(mode="difference")).station_detections["A"]
    diff = r.run(rucola.RunConfig(mode="difference", correlation_method="first_difference")).station_detections["A"]
    assert raw.neighbors_by_step == {}
    assert [n.station_id for n in diff.neighbors_by_step[1]] == ["B"]


def test_first_differences_need_consecutive_years() -> None:
    """Differences bridge neither a gap in a record nor a year missing from the data."""
    years = [2000, 2001, 2002, 2004, 2005, 2006, 2007]  # no station has 2003
    a = dict(zip(years, [1.0, 2.0, 4.0, 90.0, 93.0, 97.0, 98.0], strict=True))
    b = dict(zip(years, [5.0, 6.0, 8.0, 0.0, 3.0, 7.0, 8.0], strict=True))
    del b[2006]
    wide = _wide({"A": a, "B": b}, years)

    # Consecutive in both: 2001, 2002 and 2005, with identical changes
    assert build_correlation_cache(wide, 3, "first_difference")["A"]["B"] == pytest.approx(1.0)
    assert build_correlation_cache(wide, 4, "first_difference")["A"] == {}


@pytest.mark.parametrize("method", ["raw", "first_difference"])
@pytest.mark.parametrize("for_ids", [None, ["S5", "S1", "S8"], ["S4"]])
def test_correlation_cache_matches_every_pair(method: CorrelationMethod, for_ids: list[str] | None) -> None:
    """Every entry is, to the last bit, the correlation of the station with its partner, in this order."""
    rng = random.Random(6)
    years = list(_LONG_YEARS)
    series = {
        f"S{i}": {y: rng.gauss(0, 1) + y / 100 for y in years[rng.randrange(295) :] if rng.random() > _SHARE_MISSING}
        for i in range(9)
    }
    wide = _wide(series, years)
    # first_difference: a difference needs both years, so shift-and-subtract gives the same nulls
    frame = wide if method == "raw" else wide.select("year", pl.exclude("year").diff())

    cache = build_correlation_cache(wide, _OVERLAP, method, for_ids)

    expected = {}
    for a in for_ids or list(series):
        expected[a] = {}
        for b in series:
            pair = frame.select(a, b) if a != b else frame.clear()
            if len(pair.drop_nulls()) >= _OVERLAP:
                expected[a][b] = pair.select(pl.corr(a, b)).item()
    assert cache == expected
    assert any(cache.values())
    if for_ids is None:  # some pairs overlap too little, so the overlap counts matter
        assert sum(map(len, cache.values())) < len(series) * (len(series) - 1)


def test_identical_neighbors_tie_in_long_records() -> None:
    """Of two identical neighbors the first is chosen, also where pl.corr depends on the argument order.

    It does so for more than 128 values, so a correlation must not be taken over
    from the partner's row.
    """
    for seed in range(40):
        rng = random.Random(seed)
        twin = {y: 10 + rng.gauss(0, 1) for y in _LONG_YEARS}
        candidate = {y: v + rng.gauss(0, 1) for y, v in twin.items()}
        series = {"D1": twin, "A": candidate, "D2": dict(twin)}
        wide = _wide(series, list(_LONG_YEARS))

        nbrs = select_neighbors(
            "A", _rucola(series).stations, wide, max_neighbors=1, corr_cache=build_correlation_cache(wide)
        )

        assert [n.station_id for n in nbrs] == ["D1"], seed


@pytest.mark.parametrize("method", ["raw", "first_difference"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"min_overlap_years": 25},
        {"max_distance_km": 4.0, "min_correlation": -1.0},
        {"max_neighbors": 2, "allowed_ids": {"S0", "S2", "S3", "S5", "copy"}},
        {"min_neighbors": 4},
        {"max_neighbors": 2, "target_neighbors_per_year": 5},
    ],
)
def test_cached_and_uncached_selection_agree(method: CorrelationMethod, options: dict) -> None:
    """Both paths of select_neighbors return the same neighbors, with gaps, ties and missing years."""
    rng = random.Random(5)
    years = [y for y in _YEARS if y != _MISSING_YEAR]
    regional = {y: rng.gauss(0, 1) for y in years}
    series = {
        f"S{i}": {
            y: regional[y] + rng.gauss(0, 0.3 + i / 8)
            for y in years[rng.randrange(20) :]
            if rng.random() > _SHARE_MISSING
        }
        for i in range(8)
    }
    series["copy"] = dict(series["S3"])
    wide = _wide(series, years)
    stations = _rucola(series).stations.reverse()  # order must not matter
    overlap = options.get("min_overlap_years", 10)
    cache = build_correlation_cache(wide, overlap, method)

    found = 0
    for sid in series:
        fast = select_neighbors(
            sid,
            stations,
            wide,
            correlation_method=method,
            corr_cache=cache,
            dist_cache=build_distance_cache(stations),
            **options,
        )
        slow = select_neighbors(sid, stations, wide, correlation_method=method, **options)
        assert [n.station_id for n in fast] == [n.station_id for n in slow]
        assert [n.correlation for n in fast] == pytest.approx([n.correlation for n in slow])
        found += len(slow)
    assert found


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"correlation_method": "spearman"}, "correlation_method"),
        ({"min_overlap_years": 2}, "min_overlap_years"),
        ({"min_overlap_years": 10.5}, "min_overlap_years"),
        ({"min_neighbors": 0}, "min_neighbors"),
        ({"min_neighbors": 11}, "min_neighbors"),
        ({"target_neighbors_per_year": -1}, "target_neighbors_per_year"),
        ({"target_neighbors_per_year": 2.5}, "target_neighbors_per_year"),
        ({"target_neighbors_per_year": None}, "target_neighbors_per_year"),
    ],
)
def test_invalid_neighbor_options_raise(rucola_instance: rucola.Rucola, options: dict, match: str) -> None:
    """Invalid options are rejected before the run."""
    with pytest.raises(ValueError, match=match):
        rucola_instance.run(rucola.RunConfig(**options))


def test_flat_candidate_with_an_early_reference_that_is_much_colder() -> None:
    """Warmer references joining a mountain station, the only early one, are not a break in a flat record."""
    rng = random.Random(6)
    years = range(1881, 2011)
    regional = {y: rng.gauss(0, 0.6) for y in years}

    def station(level: float, first_year: int) -> Series:
        return {y: level + regional[y] + rng.gauss(0, 0.2) for y in years if y >= first_year}

    series = {"valley": station(6.5, 1881), "summit": station(2.8, 1881)}
    series |= {"late1": station(7.4, 1924), "late2": station(8.6, 1927)}

    result = _rucola(series).run(rucola.RunConfig(mode="difference"))

    valley = result.station_detections["valley"]
    assert [n.station_id for n in valley.neighbors_by_step[1]]
    assert valley.corrections == []


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_uncorrelated_neighbor_has_no_influence(mode: CorrectionMode) -> None:
    """A correlation of 0 gives a weight of 0, also in a year no other neighbor covers."""
    wide = _wide({"A": {2000: 10.0, 2001: 14.0}, "B": {2000: 1.0, 2001: 3.0, 2002: 8.0}})
    a = NeighborInfo("A", None, 0.9, 0.81)
    b = NeighborInfo("B", None, 0.0, 0.0)

    reference = build_reference_series(wide, [a, b], mode).to_list()

    assert reference == build_reference_series(wide, [a], mode).to_list()
    assert reference[2] is None
    assert build_reference_series(wide, [b], mode).to_list() == [None] * 3


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_separate_groups_of_records_are_each_aligned(mode: CorrectionMode) -> None:
    """Two groups without a common year are adjusted each on their own."""
    rng = random.Random(7)
    regional = {y: rng.gauss(0, 1) for y in range(2000, 2020)}
    covered = {"A": range(2000, 2006), "B": range(2003, 2009), "C": range(2010, 2016), "D": range(2013, 2020)}

    def station(level: float, years: range) -> Series:
        return {y: level * (20 + regional[y]) if mode == "ratio" else level + regional[y] for y in years}

    series = {sid: station(level, years) for level, (sid, years) in zip((9, 2, 6, 4), covered.items(), strict=True)}
    wide = _wide(series | {"X": station(7, range(2000, 2020))})
    neighbors = [NeighborInfo(sid, None, 0.9, 0.81) for sid in series]

    reference = build_reference_series(wide, neighbors, mode)
    q = dict(zip(wide["year"], compute_q_series(wide["X"], reference, mode), strict=True))

    for group in (range(2000, 2009), range(2010, 2020)):
        assert [q[y] for y in group] == pytest.approx([q[group[0]]] * len(group))


# ── the six steps ───────────────────────────────────────────────────────────


class _ScriptedTest(rucola.SNHTTest):
    """Report a break according to a script, per station and in the order it is tested.

    An entry is whether a break is found, or the year it is found in.

    Needs the Q-series to be named after the station, see ``_script``.
    """

    def __init__(self, script: Mapping[str, Sequence[int]], break_year: int) -> None:
        super().__init__()
        self.script = {sid: list(flags) for sid, flags in script.items()}
        self.break_year = break_year

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:  # noqa: ARG002
        flags = self.script.get(q_series.name, [])
        entry = flags.pop(0) if flags else False
        year, flagged = (self.break_year, entry) if isinstance(entry, bool) else (entry, True)
        return TestResult(self.name, flagged, year, 2.0 if flagged else 0.0, 1.0, 0, 1900, 2100)


def _script(monkeypatch: pytest.MonkeyPatch, script: Mapping[str, Sequence[int]], break_year: int) -> _ScriptedTest:
    original = rucola.compute_q_series

    def named(candidate: pl.Series, reference: pl.Series, mode: CorrectionMode = "ratio") -> pl.Series:
        return original(candidate, reference, mode).alias(candidate.name)

    monkeypatch.setattr(rucola, "compute_q_series", named)
    return _ScriptedTest(script, break_year)


def _used(result: rucola.DetectionResult, sid: str, step: int) -> list[str]:
    return sorted(n.station_id for n in result.station_detections[sid].neighbors_by_step[step])


def test_step_4_uses_only_homogeneous_references(monkeypatch: pytest.MonkeyPatch) -> None:
    """A station still inhomogeneous at step 3 is not a reference at step 4."""
    rng = random.Random(8)
    regional = {y: rng.gauss(0, 1) for y in _YEARS}
    series = {sid: {y: regional[y] + rng.gauss(0, 0.1) for y in _YEARS} for sid in ("A", "B", "Y")}
    test = _script(monkeypatch, {"Y": [False, True, True]}, _BREAK_YEAR)

    result = _rucola(series).run(rucola.RunConfig(mode="difference", tests=[test]))

    assert _used(result, "A", 2) == ["B", "Y"]
    assert _used(result, "A", 4) == ["B"]


def test_station_untestable_at_step_3_is_no_reference_at_step_4(monkeypatch: pytest.MonkeyPatch) -> None:
    """A corrected station that could not be re-tested is not homogeneous.

    The correction of Y is made to fail, so that Y only matches Z afterwards. Z had
    no neighbor before, so it could not vouch for Y either.
    """
    rng = random.Random(9)
    regional = {y: rng.gauss(0, 1) for y in _YEARS}
    series = {sid: {y: regional[y] + rng.gauss(0, 0.1) for y in _YEARS} for sid in ("A", "B", "Y")}
    series["Z"] = {y: (10 if y < _BREAK_YEAR else 0) + rng.gauss(0, 0.1) for y in _YEARS}
    test = _script(monkeypatch, {"Y": [False, True]}, _BREAK_YEAR)
    monkeypatch.setattr(rucola, "compute_correction_factor", lambda *_: 10.0)

    result = _rucola(series).run(rucola.RunConfig(mode="difference", tests=[test])).station_detections

    assert _STEP_3 not in result["Y"].neighbors_by_step
    assert result["Z"].neighbors_by_step == {}
    assert result["Z"].group == "UNTESTABLE"


def _double_break(short_from: int, candidate_to: int) -> dict[str, Series]:
    """Candidate A up to candidate_to, a full station B, C from short_from on and D from 1991 on.

    D is there so that C has a homogeneous reference of its own.
    """
    rng = random.Random(10)
    regional = {y: rng.gauss(0, 1) for y in _YEARS}
    spans = {"A": range(1950, candidate_to + 1), "B": _YEARS, "C": range(short_from, 2011), "D": range(1991, 2011)}
    return {sid: {y: regional[y] + rng.gauss(0, 0.1) for y in years} for sid, years in spans.items()}


# A is always found inhomogeneous. B is a reference until step 4 finds a break in
# it, so at step 6 only C and D are left.
_DOUBLE_BREAK_SCRIPT = {"A": [True] * 8, "B": [False, False, *[True] * 6]}


def test_step_6a_skips_a_segment_too_short_to_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seven years after the first break cannot show a second one."""
    test = _script(monkeypatch, _DOUBLE_BREAK_SCRIPT, 1990)
    config = rucola.RunConfig(mode="difference", tests=[test], min_overlap_years=5)

    a = _rucola(_double_break(short_from=1950, candidate_to=1996)).run(config).station_detections["A"]

    assert _STEP_6B in a.neighbors_by_step
    assert _STEP_6A not in a.neighbors_by_step
    assert _STEP_6A not in a.detections_by_step


def test_step_6b_skips_a_q_series_too_short_to_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seven years in common with the only homogeneous station cannot show a break."""
    test = _script(monkeypatch, _DOUBLE_BREAK_SCRIPT, 1970)
    config = rucola.RunConfig(mode="difference", tests=[test], min_overlap_years=5)

    a = _rucola(_double_break(short_from=1984, candidate_to=1990)).run(config).station_detections["A"]

    assert _STEP_4 in a.neighbors_by_step
    assert _STEP_6B not in a.neighbors_by_step
    assert _STEP_6B not in a.detections_by_step
    assert a.group == "IC4"
    assert [c.step for c in a.corrections] == [2]


# What A gets at each step until it reaches step 6, with breaks in 1990 and 1970:
# the first one found is the later one.
_TO_STEP_6: dict[str, tuple[int, list[int]]] = {
    "IC4": (2, [False, _LATER, False, _EARLIER]),  # steps 1 to 4
    "IC5": (4, [False, False, _LATER, _EARLIER]),  # steps 1, 2, 4 and 5
}


def _run_to_step_6(monkeypatch: pytest.MonkeyPatch, script: list[int]) -> rucola.DetectionResult:
    rng = random.Random(11)
    regional = {y: rng.gauss(0, 1) for y in _YEARS}
    series = {sid: {y: regional[y] + rng.gauss(0, 0.1) for y in _YEARS} for sid in ("A", "B", "C", "D")}
    test = _script(monkeypatch, {"A": script}, _BREAK_YEAR)
    return _rucola(series).run(rucola.RunConfig(mode="difference", tests=[test]))


@pytest.mark.parametrize("group", ["IC4", "IC5"])
def test_step_6_starts_at_the_earlier_of_the_known_breaks(monkeypatch: pytest.MonkeyPatch, group: str) -> None:
    """Also when the earlier one is the further break, found at step 4 or 5."""
    _, script = _TO_STEP_6[group]

    a = _run_to_step_6(monkeypatch, [*script, _LATER, _EARLIER]).station_detections["A"]

    q_6a = a.detections_by_step[_STEP_6A].q_series
    assert q_6a is not None
    assert [v is None for v in q_6a] == [y < _EARLIER for y in _YEARS]
    assert [(c.step, c.break_year) for c in a.corrections] == [(6, _LATER), (6, _EARLIER)]
    assert a.group == "HCC6"


@pytest.mark.parametrize("group", ["IC4", "IC5"])
@pytest.mark.parametrize("passes", [[False, False], [_LATER, False], [False, _EARLIER]])
def test_step_6_without_two_breaks_keeps_the_earlier_correction(
    monkeypatch: pytest.MonkeyPatch, group: str, passes: list[int]
) -> None:
    """The station stays inhomogeneous with the one correction it had."""
    step, script = _TO_STEP_6[group]

    result = _run_to_step_6(monkeypatch, [*script, *passes])
    a = result.station_detections["A"]

    assert a.group == group
    assert [(c.step, c.break_year) for c in a.corrections] == [(step, _LATER)]
    assert [s for s, r in a.detections_by_step.items() if r.was_applied] == [step]
    assert a.detections_by_step[step].q_series is not None
    assert _STEP_6C not in a.detections_by_step
    further = a.detections_by_step[4 if group == "IC4" else 5]
    assert (further.break_year, further.was_applied) == (_EARLIER, False)
    normalized = result.normalize().station_results["A"]
    assert normalized.group == group
    assert normalized.annual_corrected.to_list() == a.annual_corrected.to_list()
    assert a.annual_corrected.to_list() != a.annual_original.to_list()


@pytest.mark.parametrize("group", ["IC4", "IC5"])
def test_one_step_6_correction_left_is_not_labelled_as_two(monkeypatch: pytest.MonkeyPatch, group: str) -> None:
    """normalize() names an HCC6 station by the one correction it still applies."""
    _, script = _TO_STEP_6[group]
    result = _run_to_step_6(monkeypatch, [*script, _LATER, _EARLIER])

    a = result.normalize(rucola.NormalizationConfig(predicate=rucola.StepIn({_STEP_6B}))).station_results["A"]

    assert [c.step for c in a.corrections] == [6]
    assert a.group == group


def test_every_step_uses_the_correlation_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """All correlations, also those of step 6, follow the configuration."""
    calls = []
    original = rucola.build_correlation_cache

    def spy(
        wide: pl.DataFrame,
        min_overlap_years: int = 10,
        method: CorrelationMethod = "raw",
        for_ids: list[str] | None = None,
    ) -> dict:
        calls.append((min_overlap_years, method))
        return original(wide, min_overlap_years, method, for_ids)

    monkeypatch.setattr(rucola, "build_correlation_cache", spy)
    test = _script(monkeypatch, _DOUBLE_BREAK_SCRIPT, 1980)
    config = rucola.RunConfig(
        mode="difference", tests=[test], min_overlap_years=_SPY_OVERLAP, correlation_method="first_difference"
    )

    result = _rucola(_double_break(short_from=1950, candidate_to=2010)).run(config)

    assert _STEP_6B in result.station_detections["A"].neighbors_by_step
    assert set(calls) == {(_SPY_OVERLAP, "first_difference")}


def test_min_overlap_years_applies_to_the_run(rucola_instance: rucola.Rucola) -> None:
    """No pair of the 32-year records has 40 years in common."""
    result = rucola_instance.run(rucola.RunConfig(min_overlap_years=40))

    assert {d.group for d in result.station_detections.values()} == {"UNTESTABLE"}


def test_step_4_tests_stations_that_step_2_could_not(
    monkeypatch: pytest.MonkeyPatch, rucola_instance: rucola.Rucola
) -> None:
    """A station without neighbors at steps 1 and 2 is still tested against the homogeneous ones.

    In data this takes corrections that change which stations correlate, so the
    lack of neighbors is imposed here.
    """
    original = rucola.select_neighbors
    attempts = []

    def late(candidate_id: str, *args: object, **kwargs: object) -> list[NeighborInfo]:
        if candidate_id == "S3":
            attempts.append(candidate_id)
            if len(attempts) < _STEP_3:  # steps 1 and 2
                return []
        return original(candidate_id, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(rucola, "select_neighbors", late)

    s3 = rucola_instance.run().station_detections["S3"]

    assert sorted(s3.neighbors_by_step) == [_STEP_4]
    assert s3.group == "H4"


# ── target_neighbors_per_year ───────────────────────────────────────────────

# Correlation with candidate A and the years with data, best correlated first but not in column order
_RANKED: dict[str, tuple[float, range]] = {
    "late1": (0.9, range(2005, 2010)),
    "late2": (0.89, range(2005, 2010)),
    "late3": (0.85, range(2005, 2010)),
    "early1": (0.8, range(2000, 2005)),
    "early2": (0.7, range(2000, 2003)),
}
_ALL_YEARS = range(2000, 2010)


def _covering(
    options: dict[str, Any],
    ranked: Mapping[str, tuple[float, range]] = _RANKED,
    candidate: range = _ALL_YEARS,
    years: range = _ALL_YEARS,
) -> list[str]:
    """Return the neighbors of A for given correlations; of the values, only which exist counts."""
    series = {"A": dict.fromkeys(candidate, 1.0)}
    series |= {sid: dict.fromkeys(ranked[sid][1], 1.0) for sid in sorted(ranked)}
    corr_cache = {"A": {sid: corr for sid, (corr, _) in ranked.items()}}
    kwargs: dict[str, Any] = {"max_neighbors": 2} | options
    found = select_neighbors(
        "A",
        _rucola(series).stations,
        _wide(series, list(years)),
        corr_cache=corr_cache,
        **kwargs,
    )
    return [n.station_id for n in found]


@pytest.mark.parametrize(
    ("target", "added"),
    [
        (0, []),
        (1, ["early1"]),  # late3 fills no gap; with early1 none is left for early2
        (2, ["early1", "early2"]),
        (3, ["late3", "early1", "early2"]),  # listed in the order of the correlation
        (100, ["late3", "early1", "early2"]),  # more than there are
    ],
)
def test_neighbors_are_added_for_years_with_too_few(target: int, added: list[str]) -> None:
    """The best correlated are kept, and stations are added for the years that have too few."""
    assert _covering({"target_neighbors_per_year": target}) == ["late1", "late2", *added]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        # Only the candidate's own years count
        ({"candidate": range(2005, 2010)}, ["late1", "late2"]),
        # Those of the part that is tested, as in step 6
        ({"years": range(2003, 2010)}, ["late1", "late2", "early1"]),
        # Nothing to add for the gap
        ({"ranked": {s: v for s, v in _RANKED.items() if s.startswith("late")}}, ["late1", "late2"]),
        # The best correlated cover every year
        ({"ranked": _RANKED | {"late1": (0.9, _ALL_YEARS)}}, ["late1", "late2"]),
        # Of equally correlated stations the first column is taken, as everywhere
        ({"ranked": _RANKED | {"also": (0.8, range(2000, 2005))}}, ["late1", "late2", "also"]),
    ],
)
def test_which_years_and_stations_count_for_the_target(changes: dict, expected: list[str]) -> None:
    """Only stations that fill a year of the candidate that has too few are added."""
    assert _covering({"target_neighbors_per_year": 1}, **changes) == expected


def test_added_neighbors_meet_the_minimum_correlation() -> None:
    """A station below min_correlation is not added, whatever the gap."""
    options = {"target_neighbors_per_year": 5, "min_correlation": 0.75}

    assert _covering(options) == ["late1", "late2", "late3", "early1"]


def _late_network() -> dict[str, Series]:
    """Candidate X with a break in 1970; its three best neighbors start in 1980, four weaker ones cover all."""
    rng = random.Random(11)
    regional = {y: rng.gauss(0, 1) for y in _YEARS}

    def station(noise: float, first_year: int = 1950) -> Series:
        return {y: 10 + regional[y] + rng.gauss(0, noise) for y in _YEARS if y >= first_year}

    series = {f"late{i}": station(0.1, 1980) for i in range(3)}
    series |= {f"early{i}": station(0.2) for i in range(4)}
    series["X"] = {y: v - 2 * (y < _EARLIER) for y, v in station(0.1).items()}
    return series


def test_run_adds_neighbors_where_records_start_late() -> None:
    """A break before the best neighbors start is found with stations added for those years."""
    data = _rucola(_late_network())
    config = rucola.RunConfig(mode="difference", max_neighbors=3, target_neighbors_per_year=2)
    off = data.run(rucola.RunConfig(mode="difference", max_neighbors=3))

    result = data.run(config)

    assert _used(off, "X", 1) == ["late0", "late1", "late2"]
    assert _used(result, "X", 1) == ["early2", "early3", "late0", "late1", "late2"]
    (correction,) = result.station_detections["X"].corrections
    assert correction.break_year == _EARLIER
    assert correction.factor == pytest.approx(2, abs=0.3)
    assert not off.station_detections["X"].corrections
    # The predicate counts the added stations too
    counted = rucola.NormalizationConfig(predicate=rucola.NeighborCountAbove(4))
    assert result.normalize(counted).station_results["X"].corrections
    # The final check and stability() choose neighbors in the same way
    checked = data.run(replace(config, final_check=True))
    assert checked.station_detections["X"].corrections == [correction]
    shares = data.stability(config, n_subsets=3, drop=0.1)
    assert shares.filter(pl.col("station_id") == "X")["break_year"].to_list() == [_EARLIER]


def test_target_is_off_by_default_and_changes_nothing_with_complete_records(
    rucola_instance: rucola.Rucola,
) -> None:
    """With records that all cover the same years, there is no year to add a station for."""
    assert rucola.RunConfig().target_neighbors_per_year == 0
    config = rucola.RunConfig(max_neighbors=3, min_correlation=0.0)

    complete = rucola_instance.run(config)
    covered = rucola_instance.run(replace(config, target_neighbors_per_year=3))

    assert covered.station_detections == complete.station_detections


def test_target_is_saved_with_the_result(tmp_path: Path) -> None:
    """The option survives JSON, and configurations saved without it have it off."""
    config = rucola.RunConfig(mode="difference", max_neighbors=3, target_neighbors_per_year=2)
    assert rucola.RunConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == replace(config, tests=ANY)
    older = {k: v for k, v in config.to_dict().items() if k != "target_neighbors_per_year"}
    assert rucola.RunConfig.from_dict(older).target_neighbors_per_year == 0

    result = _rucola(_late_network()).run(config)
    result.to_json(tmp_path / "result.json")
    loaded = rucola.DetectionResult.from_json(tmp_path / "result.json")

    assert loaded.run_config == result.run_config
    assert loaded.run_config is not None
    assert loaded.run_config["target_neighbors_per_year"] == config.target_neighbors_per_year
    assert loaded.station_detections == result.station_detections
