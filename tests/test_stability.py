"""Rucola.stability(): how often each break returns on random subsets of the stations."""

# ruff: noqa: PLR2004  # the numbers are those of the cases

from __future__ import annotations

import sys
from datetime import date
from types import ModuleType
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import rucola
from benchmarks.synthetic import make_network
from rucola._stability import _returned

if TYPE_CHECKING:
    from rucola import DetectionResult

_CONFIG = rucola.RunConfig()
_SCHEMA = {
    "station_id": pl.String,
    "break_year": pl.Int32,
    "factor": pl.Float64,
    "share": pl.Float64,
    "n_subsets": pl.Int32,
}


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[set[str]]:
    """Record the stations of every call of run()."""
    seen: list[set[str]] = []
    run = rucola.Rucola.run

    def spy(self: rucola.Rucola, config: rucola.RunConfig | None = None) -> DetectionResult:
        seen.append(set(self.stations["station_id"]))
        assert set(self.values["station_id"]) <= seen[-1]
        return run(self, config)

    monkeypatch.setattr(rucola.Rucola, "run", spy)
    return seen


def _only(values_df: pl.DataFrame, stations_df: pl.DataFrame, ids: list[str]) -> rucola.Rucola:
    return rucola.Rucola.from_polars(
        values_df.filter(pl.col("station_id").is_in(ids)), stations_df.filter(pl.col("station_id").is_in(ids))
    )


def test_clear_break_returns_in_every_subset(rucola_instance: rucola.Rucola) -> None:
    """A clear break returns everywhere, and the corrections are those of run()."""
    result = rucola_instance.stability()
    assert result.schema == pl.Schema(_SCHEMA)
    corrections = rucola_instance.run().normalize().corrections
    assert_frame_equal(
        result.select("station_id", "break_year", "factor"),
        corrections.select("station_id", "break_year", "factor"),
        check_dtypes=False,
    )
    row = result.row(by_predicate=pl.col("station_id") == "S1", named=True)
    assert row["share"] == 1.0
    assert 0 < row["n_subsets"] <= 20


def test_station_counts_only_in_subsets_that_contain_it(rucola_instance: rucola.Rucola, runs: list[set[str]]) -> None:
    """n_subsets counts the subsets with the station."""
    result = rucola_instance.stability(n_subsets=10)
    full, subsets = runs[0], runs[1:]
    assert len(full) == 5
    assert [len(s) for s in subsets] == [4] * 10  # at least one station is left out
    for sid, n in result.select("station_id", "n_subsets").iter_rows():
        assert n == sum(sid in s for s in subsets)
    assert result["n_subsets"][0] < 10


def test_drop_rounds_to_whole_stations_and_keeps_one(rucola_instance: rucola.Rucola, runs: list[set[str]]) -> None:
    """Small networks lose at least one station, never all."""
    rucola_instance.stability(n_subsets=1, drop=0.5)  # 2.5 of 5 stations
    rucola_instance.stability(n_subsets=1, drop=0.99)
    assert [len(s) for s in runs] == [5, 2, 5, 1]


def test_seed(values_df: pl.DataFrame, stations_df: pl.DataFrame, runs: list[set[str]]) -> None:
    """The seed fixes the subsets."""
    data = rucola.Rucola.from_polars(values_df, stations_df)
    first = data.stability(n_subsets=8, seed=3)
    drawn = runs[1:]
    assert_frame_equal(data.stability(n_subsets=8, seed=3), first)
    assert runs[10:] == drawn
    data.stability(n_subsets=8, seed=4)
    assert runs[19:] != drawn


def test_order_of_stations_does_not_matter(
    values_df: pl.DataFrame, stations_df: pl.DataFrame, runs: list[set[str]]
) -> None:
    """The same subsets and shares for stations and values in reverse order."""
    first = rucola.Rucola.from_polars(values_df, stations_df).stability(n_subsets=8)
    drawn = list(runs)
    runs.clear()
    turned = rucola.Rucola.from_polars(values_df.reverse(), stations_df.reverse()).stability(n_subsets=8)
    assert runs == drawn
    assert_frame_equal(turned, first, rel_tol=1e-9)


def test_untestable_station_counts_as_not_returned(values_df: pl.DataFrame, stations_df: pl.DataFrame) -> None:
    """A subset in which a station cannot be tested counts against its breaks."""
    # Of two stations one is left out, so the other has no neighbor
    result = _only(values_df, stations_df, ["S1", "S2"]).stability(n_subsets=10)
    assert result.height > 0
    assert set(result["share"]) == {0.0}


def test_station_in_no_subset_has_no_share(values_df: pl.DataFrame, stations_df: pl.DataFrame) -> None:
    """Without a subset containing the station there is no share."""
    result = _only(values_df, stations_df, ["S1", "S2"]).stability(n_subsets=1)
    absent = result.filter(pl.col("n_subsets") == 0)
    assert absent.height > 0
    assert absent["share"].null_count() == absent.height


def test_short_station_is_not_drawn(values_df: pl.DataFrame, stations_df: pl.DataFrame, runs: list[set[str]]) -> None:
    """INSUFFICIENT_DATA stations are not used, so leaving them out would change nothing."""
    short = values_df.filter((pl.col("station_id") != "S5") | (pl.col("date") >= date(2015, 1, 1)))
    rucola.Rucola.from_polars(short, stations_df).stability(n_subsets=10)
    assert all("S5" in s and len(s) == 4 for s in runs[1:])


def test_station_ids_and_callback(rucola_instance: rucola.Rucola) -> None:
    """station_ids limits the rows only; on_step is not called."""
    steps: list[int] = []
    everything = rucola_instance.stability(n_subsets=5)
    some = rucola_instance.stability(
        rucola.RunConfig(station_ids=["S1"], on_step=lambda step, _: steps.append(step)), n_subsets=5
    )
    assert_frame_equal(some, everything.filter(pl.col("station_id") == "S1"))
    assert not steps


def test_no_break_needs_no_subsets(values_df: pl.DataFrame, stations_df: pl.DataFrame, runs: list[set[str]]) -> None:
    """Without a correction there is one run and an empty frame."""
    result = _only(values_df, stations_df, ["S2"]).stability()
    assert_frame_equal(result, pl.DataFrame(schema=_SCHEMA))
    assert len(runs) == 1


def test_missing_tqdm_warns_once(rucola_instance: rucola.Rucola, monkeypatch: pytest.MonkeyPatch) -> None:
    """One warning for all runs."""
    monkeypatch.setitem(sys.modules, "tqdm", None)
    with pytest.warns(UserWarning, match="tqdm is not installed") as found:
        rucola_instance.stability(rucola.RunConfig(progress=True), n_subsets=2)
    assert len(found) == 1
    assert found[0].filename == __file__  # points to the caller, not into rucola


class _Bar:
    """Stands in for tqdm and records what is done with it."""

    made: list[_Bar]

    def __init__(self, **options: Any) -> None:  # noqa: ANN401
        self.total, self.updates, self.closed = options["total"], 0, False
        self.made.append(self)

    def update(self, n: int) -> None:
        self.updates += n

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(("ids", "updates"), [(["S1", "S2", "S3", "S4", "S5"], 4), (["S2"], 1)])
def test_one_progress_bar(
    values_df: pl.DataFrame,
    stations_df: pl.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    ids: list[str],
    updates: int,
) -> None:
    """One bar counts the runs, none shows the steps, and it is closed, also without a break."""
    module = ModuleType("tqdm")
    monkeypatch.setattr(module, "tqdm", _Bar, raising=False)
    monkeypatch.setitem(sys.modules, "tqdm", module)
    monkeypatch.setattr(_Bar, "made", [], raising=False)
    _only(values_df, stations_df, ids).stability(rucola.RunConfig(progress=True), n_subsets=3)
    (bar,) = _Bar.made
    assert (bar.total, bar.updates, bar.closed) == (4, updates, True)


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"n_subsets": 0}, "n_subsets"),
        ({"n_subsets": 2.5}, "n_subsets"),
        ({"drop": 0}, "drop"),
        ({"drop": 1}, "drop"),
        ({"drop": float("nan")}, "drop"),
        ({"window": -1}, "window"),
        ({"window": 1.5}, "window"),
        ({"seed": None}, "seed"),
        ({"config": rucola.RunConfig(station_ids=["nope"])}, "Unknown station_id"),
    ],
)
def test_invalid_arguments(rucola_instance: rucola.Rucola, arguments: dict[str, Any], match: str) -> None:
    """Arguments out of range raise."""
    with pytest.raises(ValueError, match=match):
        rucola_instance.stability(**arguments)


@pytest.mark.parametrize(
    ("breaks", "others", "returned"),
    [
        ([1950], [1952], {1950}),
        ([1950], [1953], set()),
        ([1950], [], set()),
        # One correction stands for one of two close breaks, the nearer one
        ([1950, 1953], [1952], {1953}),
        ([1950, 1953], [1951], {1950}),
        # As many as possible, even if the nearest pair would leave the other one alone
        ([1950, 1953], [1952, 1955], {1950, 1953}),
        ([1950, 1970], [1969, 1971], {1970}),
    ],
)
def test_returned(breaks: list[int], others: list[int], returned: set[int]) -> None:
    """Breaks and corrections are paired one to one."""
    assert _returned(breaks, others, 2) == returned


@pytest.mark.parametrize("window", [0, 7])
def test_window_is_the_one_passed(rucola_instance: rucola.Rucola, monkeypatch: pytest.MonkeyPatch, window: int) -> None:
    """The breaks are matched within the window of the call."""
    seen: set[int] = set()

    def spy(breaks: list[int], others: list[int], window: int) -> set[int]:
        seen.add(window)
        return _returned(breaks, others, window)

    monkeypatch.setattr("rucola._stability._returned", spy)
    rucola_instance.stability(n_subsets=2, window=window)
    assert seen == {window}


@pytest.mark.slow
def test_real_breaks_return_more_often_than_false_ones() -> None:
    """In simulated networks the share tells real from false corrections."""
    real: list[float] = []
    false: list[float] = []
    for seed in range(25):
        network = make_network(seed, "difference")
        data = rucola.Rucola.from_polars(network.values(), network.stations())
        result = data.stability(rucola.RunConfig(mode="difference"))
        for sid, year, share in result.select("station_id", "break_year", "share").iter_rows():
            found = any(abs(year - b.year) <= 2 for b in network.breaks[sid])
            (real if found else false).append(share)
    assert len(real) > 50
    assert len(false) > 10
    assert sum(real) / len(real) > sum(false) / len(false) + 0.2
