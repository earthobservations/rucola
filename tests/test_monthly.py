"""Monthly factors: HomogenizationResult.estimate_monthly and their use by apply_to."""

# ruff: noqa: PLR2004
from __future__ import annotations

import json
import math
import random
import warnings
from datetime import date
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

import rucola
from rucola import NormalizationConfig, RunConfig
from rucola._monthly import (
    _compared_segment,
    _limit_outliers,
    _monthly_steps,
    _rescale,
    _seasonal_deviation,
)
from rucola._results import CorrectionRecord, HomogenizationResult, StationResult, _reference_stations

if TYPE_CHECKING:
    from pathlib import Path

    from rucola._algorithms import CorrectionMode

_YEARS = range(1961, 2021)
_BREAK = 1991
_IDS = "ABCDEFGHIJ"


def _offset(month: int, amplitude: float) -> float:
    """Return the true correction of a temperature break: 0.8 on average, largest in July."""
    return 0.8 + amplitude * math.cos(2 * math.pi * (month - 7) / 12)


def _network(  # noqa: PLR0913
    amplitude: float = 0.8,
    *,
    ratio: bool = False,
    dry: tuple[int, ...] = (),
    seed: int = 0,
    noise: float = 0.3,
    breaks: tuple[int, ...] = (_BREAK,),
) -> pl.DataFrame:
    """Monthly values of ten stations; before each year in `breaks` station A is off."""
    rng = random.Random(seed)
    rows = []
    for year in _YEARS:
        for month in range(1, 13):
            if month == 1:
                wet = rng.gauss(0, 0.6) if ratio else 0.0  # wet and dry years, shared by all stations
            regional = rng.gauss(0, 1.0) + wet
            for sid in _IDS:
                own = regional + rng.gauss(0, noise)
                if ratio:
                    value = 0.0 if month in dry else 60 * math.exp(0.3 * own)
                else:
                    value = 9 - 9 * math.cos(2 * math.pi * (month - 1) / 12) + own
                for b in breaks:
                    if sid == "A" and year < b:
                        # ratio: too little by 25 % on average, in winter more than in summer
                        value = (
                            value / math.exp(0.3 + amplitude * math.cos(2 * math.pi * (month - 1) / 12))
                            if ratio
                            else value - _offset(month, amplitude)
                        )
                rows.append((sid, date(year, month, 1), value))
    return pl.DataFrame(rows, schema=["station_id", "date", "value"], orient="row")


def _run(monthly: pl.DataFrame, mode: CorrectionMode = "difference", **config: Any) -> HomogenizationResult:  # noqa: ANN401
    aggregate = rucola.compute_annual_means if mode == "difference" else rucola.compute_annual_totals
    detection = rucola.Rucola.from_polars(aggregate(monthly)).run(RunConfig(mode=mode, **config))
    # Corrections of station A only: those of the other stations are false alarms here
    return detection.normalize(NormalizationConfig(predicate=rucola.StationIn({"A"})))


@pytest.fixture(scope="module")
def monthly() -> pl.DataFrame:
    """Return the monthly data of the default network."""
    return _network()


@pytest.fixture(scope="module")
def result(monthly: pl.DataFrame) -> HomogenizationResult:
    """Return its homogenization result."""
    return _run(monthly)


@pytest.fixture(scope="module")
def estimated(result: HomogenizationResult, monthly: pl.DataFrame) -> HomogenizationResult:
    """Return the result with monthly factors."""
    return result.estimate_monthly(monthly)


def _correction(result: HomogenizationResult, sid: str = "A") -> CorrectionRecord:
    (correction,) = result.station_results[sid].corrections
    return correction


def _manual(
    corrections: list[tuple[int, float, list[float] | None]], mode: CorrectionMode = "ratio", sid: str = "A"
) -> HomogenizationResult:
    """Build a result with these (break_year, factor, monthly_factors) for one station."""
    empty = pl.Series(sid, [], dtype=pl.Float64)
    station = StationResult(
        station_id=sid,
        group="HC4",
        corrections=[CorrectionRecord(2, y, f, m) for y, f, m in corrections],
        neighbors_by_step={},
        annual_original=empty,
        annual_corrected=empty,
        years=pl.Series("year", [], dtype=pl.Int64),
    )
    return HomogenizationResult({sid: station}, "unspecified", mode=mode)


def _days(first: date, last: date, value: float = 1.0) -> pl.DataFrame:
    days = pl.date_range(first, last, "1d", eager=True)
    return pl.DataFrame({"station_id": "A", "date": days, "value": value})


def _month_means(frame: pl.DataFrame) -> dict[tuple[int, int], float]:
    means = frame.group_by(pl.col("date").dt.year().alias("y"), pl.col("date").dt.month().alias("m")).agg(
        pl.col("value").mean()
    )
    return {(y, m): v for y, m, v in means.iter_rows()}


_SHAPE = [1.6, 1.5, 1.3, 1.1, 0.9, 0.8, 0.75, 0.8, 0.95, 1.1, 1.3, 1.5]


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_strong_seasonal_cycle_is_recovered(estimated: HomogenizationResult) -> None:
    """The monthly offsets follow the true cycle."""
    factors = _correction(estimated).monthly_factors
    assert factors is not None
    for month, value in enumerate(factors, start=1):
        assert value == pytest.approx(_offset(month, 0.8), abs=0.25)


@pytest.mark.unit
def test_mean_of_monthly_offsets_is_the_annual_offset(estimated: HomogenizationResult) -> None:
    """The annual correction stays the same."""
    for station in estimated.station_results.values():
        for c in station.corrections:
            assert c.monthly_factors is not None
            assert sum(c.monthly_factors) / 12 == pytest.approx(c.factor)


@pytest.mark.unit
def test_without_seasonal_cycle_the_factors_stay_close_to_the_annual_one() -> None:
    """Noise alone is shrunk away."""
    data = _network(0.0)
    result = _run(data).estimate_monthly(data)
    correction = _correction(result)
    assert correction.monthly_factors is not None
    for value in correction.monthly_factors:
        assert value == pytest.approx(correction.factor, abs=0.15)


@pytest.mark.unit
def test_data_without_noise_gives_the_exact_cycle() -> None:
    """A cycle of one harmonic is recovered exactly from exact data."""
    data = _network(noise=0.0)
    detection = rucola.Rucola.from_polars(rucola.compute_annual_means(data)).run(RunConfig(mode="difference"))
    # Only station A is off; the exact annual offset, and no corrections elsewhere
    overrides: dict[str, list[tuple[int, float]]] = {sid: [] for sid in _IDS}
    overrides["A"] = [(_BREAK, 0.8)]
    result = detection.normalize(NormalizationConfig(overrides=overrides))
    factors = _correction(result.estimate_monthly(data)).monthly_factors
    assert factors == pytest.approx([_offset(m, 0.8) for m in range(1, 13)], abs=1e-6)


def _with_corrections(data: pl.DataFrame, corrections: list[tuple[int, float]]) -> HomogenizationResult:
    """Return a result of ratio data with exactly these annual corrections of station A."""
    detection = rucola.Rucola.from_polars(rucola.compute_annual_totals(data)).run()
    overrides: dict[str, list[tuple[int, float]]] = {sid: [] for sid in _IDS}
    overrides["A"] = corrections
    return detection.normalize(NormalizationConfig(overrides=overrides))


def _total_ratio(data: pl.DataFrame, factors: list[float], before: int) -> float:
    """Corrected over uncorrected mean annual total of station A before `before`."""
    climate = (
        data.filter(pl.col("station_id") == "A", pl.col("date") < date(before, 1, 1))
        .group_by(pl.col("date").dt.month().alias("m"))
        .agg(pl.col("value").mean())
        .sort("m")["value"]
        .to_list()
    )
    return sum(c * f for c, f in zip(climate, factors, strict=True)) / sum(climate)


@pytest.mark.unit
def test_ratio_factors_keep_the_annual_total_of_each_segment() -> None:
    """With two breaks, both segments keep their annual total."""
    data = _network(0.25, ratio=True, breaks=(1981, 2001))
    result = _with_corrections(data, [(1981, math.exp(0.3)), (2001, math.exp(0.28))])
    station = result.estimate_monthly(data).station_results["A"]
    first, second = station.corrections
    assert first.monthly_factors is not None
    assert second.monthly_factors is not None
    cumulative = [a * b for a, b in zip(first.monthly_factors, second.monthly_factors, strict=True)]
    # Before the first break both corrections apply, between the breaks the second one
    assert _total_ratio(data, cumulative, first.break_year) == pytest.approx(first.factor * second.factor)
    between = data.filter(pl.col("date") >= date(first.break_year, 1, 1))
    assert _total_ratio(between, second.monthly_factors, second.break_year) == pytest.approx(second.factor)
    # Winter needs the larger correction
    assert cumulative[0] > cumulative[6]


@pytest.mark.unit
def test_dry_months_give_positive_factors_and_no_negative_precipitation() -> None:
    """Months without any precipitation are filled by the yearly cycle."""
    data = _network(0.25, ratio=True, dry=(6, 7, 8))
    result = _with_corrections(data, [(_BREAK, 1.4)]).estimate_monthly(data)
    factors = _correction(result).monthly_factors
    assert factors is not None
    assert all(0 < f < 5 for f in factors)
    for frame in (data, _days(date(1988, 1, 1), date(1992, 12, 31), 2.0)):
        assert (result.apply_to(frame)["value"] >= 0).all()


@pytest.mark.unit
def test_estimate_returns_a_copy_and_leaves_the_result_unchanged(
    result: HomogenizationResult, monthly: pl.DataFrame
) -> None:
    """Without the call, nothing changes."""
    before = json.dumps(result.to_dict())
    new = result.estimate_monthly(monthly)
    assert json.dumps(result.to_dict()) == before
    assert "monthly_factors" not in before
    assert "monthly_factors" not in result.corrections.columns
    assert new.station_results["A"].annual_corrected.equals(result.station_results["A"].annual_corrected)
    assert _correction(new).factor == _correction(result).factor
    assert new.corrections["monthly_factors"].list.len().to_list() == [12] * new.corrections.height
    assert new.estimate_monthly(monthly) == new


@pytest.mark.unit
def test_missing_months_and_extra_stations_are_accepted(result: HomogenizationResult, monthly: pl.DataFrame) -> None:
    """Gaps and unknown stations need no warning."""
    gappy = monthly.sample(fraction=0.95, seed=1, shuffle=False)
    extra = monthly.filter(pl.col("station_id") == "B").with_columns(station_id=pl.lit("Z"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new = result.estimate_monthly(pl.concat([gappy, extra]))
    assert _correction(new).monthly_factors is not None


def _one_warning(result: HomogenizationResult, data: pl.DataFrame) -> tuple[HomogenizationResult, str]:
    with pytest.warns(UserWarning, match="estimate_monthly") as caught:
        new = result.estimate_monthly(data)
    assert len(caught) == 1
    return new, str(caught[0].message)


@pytest.mark.unit
def test_station_without_data_keeps_the_constant_factor(result: HomogenizationResult, monthly: pl.DataFrame) -> None:
    """It is reported in one warning."""
    new, message = _one_warning(result, monthly.filter(pl.col("station_id") != "A"))
    assert _correction(new).monthly_factors is None
    assert "no monthly data of the station" in message


@pytest.mark.unit
def test_missing_reference_station_is_left_out_and_reported(
    result: HomogenizationResult, monthly: pl.DataFrame
) -> None:
    """The others still give an estimate."""
    reference = _reference_stations(result.station_results["A"])[0].station_id
    new, message = _one_warning(result, monthly.filter(pl.col("station_id") != reference))
    assert _correction(new).monthly_factors is not None
    assert "without some of their reference stations" in message


@pytest.mark.unit
def test_subset_of_stations_keeps_the_constant_factor(monthly: pl.DataFrame) -> None:
    """The corrections of the reference stations are unknown then."""
    subset = _run(monthly, station_ids=["A"])
    new, message = _one_warning(subset, monthly)
    assert _correction(new).monthly_factors is None
    assert "no reference station both in the result and in the data" in message


@pytest.mark.unit
def test_result_without_neighbors_keeps_the_constant_factor(
    result: HomogenizationResult, monthly: pl.DataFrame
) -> None:
    """As for a result saved without them."""
    saved = result.to_dict()
    for station in saved["station_results"].values():
        del station["neighbors_by_step"]
    new, message = _one_warning(HomogenizationResult.from_dict(saved), monthly)
    assert _correction(new).monthly_factors is None
    assert "no reference stations recorded" in message


@pytest.mark.unit
def test_short_segment_keeps_the_constant_factor(monthly: pl.DataFrame) -> None:
    """Two years are too few."""
    # A manual break two years after the start leaves only two values of each month before it
    config = NormalizationConfig(overrides={"A": [(1963, 0.5)]})
    detection = rucola.Rucola.from_polars(rucola.compute_annual_means(monthly)).run(RunConfig(mode="difference"))
    new, message = _one_warning(detection.normalize(config), monthly)
    assert _correction(new).monthly_factors is None
    assert "too few monthly values" in message


@pytest.mark.unit
def test_manual_override_keeps_its_annual_offset(monthly: pl.DataFrame) -> None:
    """The seasonal cycle is estimated, the annual offset is the given one."""
    detection = rucola.Rucola.from_polars(rucola.compute_annual_means(monthly)).run(RunConfig(mode="difference"))
    result = detection.normalize(NormalizationConfig(overrides={"A": [(_BREAK, 0.5)]}))
    factors = _correction(result.estimate_monthly(monthly)).monthly_factors
    assert factors is not None
    assert sum(factors) / 12 == pytest.approx(0.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "config",
    [
        {"final_check": True},
        {"tests": [rucola.SNHTTest(), rucola.BuishandTest(), rucola.PettittTest()]},
    ],
    ids=["final_check", "several_tests"],
)
def test_other_settings(monthly: pl.DataFrame, config: dict) -> None:
    """The final check and several tests work as well."""
    corrections = _run(monthly, **config).estimate_monthly(monthly).station_results["A"].corrections
    assert corrections
    factors = [sum(c.monthly_factors[m] for c in corrections if c.monthly_factors) for m in range(12)]
    assert factors[6] - factors[0] == pytest.approx(1.6, abs=0.3)


@pytest.mark.unit
@pytest.mark.parametrize("change", [pl.col("value") + 273.15, pl.col("value") * 1.8 + 32], ids=["kelvin", "fahrenheit"])
def test_data_in_another_unit_raise(result: HomogenizationResult, monthly: pl.DataFrame, change: pl.Expr) -> None:
    """The yearly means must fit the annual series."""
    with pytest.raises(ValueError, match="do not fit the annual series"):
        result.estimate_monthly(monthly.with_columns(change))


@pytest.mark.unit
def test_corrected_data_raise(result: HomogenizationResult, monthly: pl.DataFrame) -> None:
    """Corrected data would hide the break."""
    with pytest.raises(ValueError, match="already corrected"):
        result.estimate_monthly(result.apply_to(monthly))


@pytest.mark.unit
def test_input_of_wrong_kind_raises(result: HomogenizationResult, monthly: pl.DataFrame) -> None:
    """Only monthly data of one parameter are accepted."""
    with pytest.raises(ValueError, match="must be monthly data"):
        result.estimate_monthly(_days(date(2000, 1, 1), date(2001, 12, 31)))
    with pytest.raises(ValueError, match="must be monthly data"):
        result.estimate_monthly(rucola.compute_annual_means(monthly))
    with pytest.raises(ValueError, match="must be monthly data"):
        result.estimate_monthly(pl.concat([monthly, monthly]))
    with pytest.raises(TypeError, match="LazyFrame"):
        result.estimate_monthly(monthly.lazy())  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="multiple parameters"):
        result.estimate_monthly(
            monthly.with_columns(
                parameter=pl.when(pl.col("station_id") == "A").then(pl.lit("x")).otherwise(pl.lit("y"))
            )
        )


@pytest.mark.unit
def test_result_without_mode_raises(result: HomogenizationResult, monthly: pl.DataFrame) -> None:
    """The mode is not guessed."""
    saved = result.to_dict()
    del saved["mode"]
    with pytest.raises(ValueError, match="does not record its correction mode"):
        HomogenizationResult.from_dict(saved).estimate_monthly(monthly)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ([(1981, 1.1), (1981, 1.2)], "two corrections in one year"),
        ([(1981, 0.0)], "a factor that is not positive"),
    ],
    ids=["same_year", "zero"],
)
def test_overrides_that_allow_no_cycle(overrides: list[tuple[int, float]], reason: str) -> None:
    """They keep their constant factors."""
    data = _network(0.25, ratio=True)
    new, message = _one_warning(_with_corrections(data, overrides), data)
    assert all(c.monthly_factors is None for c in new.station_results["A"].corrections)
    assert reason in message


@pytest.mark.unit
def test_other_parameter_name_warns(result: HomogenizationResult, monthly: pl.DataFrame) -> None:
    """As apply_to does."""
    saved = result.to_dict() | {"parameter": "temperature"}
    with pytest.warns(UserWarning, match="for parameter 'temperature'"):
        HomogenizationResult.from_dict(saved).estimate_monthly(monthly.with_columns(parameter=pl.lit("tmk")))


# ---------------------------------------------------------------------------
# apply_to
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_monthly_values_get_the_factor_of_their_month() -> None:
    """Before the break only."""
    result = _manual([(2000, 1.1, _SHAPE)])
    data = _network(ratio=True).filter(pl.col("station_id") == "A").with_columns(value=pl.lit(10.0))
    out = result.apply_to(data)
    for day, value in out.select("date", "value").iter_rows():
        assert value == pytest.approx(10 * _SHAPE[day.month - 1] if day.year < 2000 else 10)


@pytest.mark.unit
def test_annual_values_get_the_annual_factor() -> None:
    """Integer years and dates alike."""
    result = _manual([(2000, 1.1, _SHAPE)])
    years = pl.DataFrame({"station_id": "A", "date": range(1996, 2004), "value": 10.0})
    assert result.apply_to(years)["value"].to_list() == pytest.approx([11.0] * 4 + [10.0] * 4)
    dated = years.with_columns(date=pl.date(pl.col("date"), 1, 1))
    assert result.apply_to(dated)["value"].to_list() == pytest.approx([11.0] * 4 + [10.0] * 4)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_daily_correction_keeps_the_monthly_means_over_leap_years(mode: CorrectionMode) -> None:
    """And changes smoothly over year ends and 29 February."""
    factors = _SHAPE if mode == "ratio" else [f - 1 for f in _SHAPE]
    result = _manual([(2010, 1.1, factors)], mode)
    data = _days(date(1999, 1, 1), date(2009, 12, 31), 1.0 if mode == "ratio" else 0.0)
    out = result.apply_to(data)
    for (_, month), mean in _month_means(out).items():
        assert mean == pytest.approx(factors[month - 1])
    # Smooth: nowhere more than a small step from one day to the next, also at year ends
    assert (out["value"].diff().drop_nulls().abs() < 0.015).all()


@pytest.mark.unit
def test_daily_values_of_a_year_do_not_depend_on_the_other_data() -> None:
    """The interpolation does not depend on the range of the data."""
    result = _manual([(2030, 1.1, _SHAPE)])
    one = result.apply_to(_days(date(2000, 1, 1), date(2000, 12, 31)))["value"]
    many = result.apply_to(_days(date(1950, 1, 1), date(2020, 12, 31))).filter(pl.col("date").dt.year() == 2000)
    assert one.to_list() == pytest.approx(many["value"].to_list(), abs=1e-12)


@pytest.mark.unit
def test_break_inside_a_month_switches_the_curve_on_that_day() -> None:
    """With an exact break date."""
    result = _manual([(2000, 1.1, _SHAPE)])
    switch = date(2000, 7, 15)
    data = _days(date(1999, 1, 1), date(2001, 12, 31))
    out = result.apply_to(data, break_dates={"A": {2000: switch}})
    unbroken = _manual([(2030, 1.1, _SHAPE)]).apply_to(data)
    expected = pl.when(pl.col("date") < switch).then(pl.col("value")).otherwise(1.0)
    assert out["value"].to_list() == pytest.approx(unbroken.select(expected)["value"].to_list())


@pytest.mark.unit
def test_two_breaks_keep_the_monthly_means_of_both_together() -> None:
    """The curve is fitted to all corrections of a segment together."""
    second = [2 - f for f in _SHAPE]
    result = _manual([(1995, 1.1, _SHAPE), (2005, 0.9, second)])
    means = _month_means(result.apply_to(_days(date(1990, 1, 1), date(2009, 12, 31))))
    for (year, month), mean in means.items():
        a, b = _SHAPE[month - 1], second[month - 1]
        assert mean == pytest.approx(a * b if year < 1995 else b if year < 2005 else 1.0)


@pytest.mark.unit
def test_correction_without_monthly_factors_stays_constant() -> None:
    """It combines with the others."""
    result = _manual([(1995, 2.0, None), (2005, 0.9, _SHAPE)])
    means = _month_means(result.apply_to(_days(date(1990, 1, 1), date(2009, 12, 31))))
    assert means[1990, 1] == pytest.approx(2.0 * _SHAPE[0])
    assert means[2000, 1] == pytest.approx(_SHAPE[0])


@pytest.mark.unit
def test_sharp_changes_give_no_negative_ratio_and_keep_the_mean() -> None:
    """Overshoot is damped."""
    factors = [3.0, 3.0, 0.05, 3.0, 3.0, 3.0, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    out = _manual([(2010, 2.0, factors)]).apply_to(_days(date(2000, 1, 1), date(2001, 12, 31)))
    assert (out["value"] >= 0).all()
    for (_, month), mean in _month_means(out).items():
        assert mean == pytest.approx(factors[month - 1], abs=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize(
    "days",
    [
        [date(2000, 5, 3)],
        [date(2000, 1, 1), date(2000, 3, 9)],
        [date(year, 7, 15) for year in range(1990, 2000)],
    ],
    ids=["one_value", "two_values", "one_a_year_mid_year"],
)
def test_unclear_resolution_raises(days: list[date]) -> None:
    """The resolution is not guessed."""
    data = pl.DataFrame({"station_id": "A", "date": days, "value": 1.0})
    with pytest.raises(ValueError, match="resolution"):
        _manual([(2010, 1.1, _SHAPE)]).apply_to(data)
    # Without monthly factors, or after the break, nothing depends on it
    _manual([(2010, 1.1, None)]).apply_to(data)
    _manual([(1980, 1.1, _SHAPE)]).apply_to(data)


@pytest.mark.unit
def test_resolution_can_be_passed() -> None:
    """And must not contradict the dates."""
    result = _manual([(2010, 1.1, _SHAPE)])
    one = pl.DataFrame({"station_id": "A", "date": [date(2000, 7, 1)], "value": 1.0})
    assert result.apply_to(one, resolution="monthly")["value"].item() == pytest.approx(_SHAPE[6])
    assert result.apply_to(one, resolution="annual")["value"].item() == pytest.approx(1.1)
    assert result.apply_to(one, resolution="daily")["value"].item() == pytest.approx(_SHAPE[6], abs=0.05)
    hours = pl.DataFrame(
        {"station_id": "A", "date": [date(2000, 7, 1), date(2000, 7, 1), date(2000, 7, 2)], "value": 1.0}
    )
    assert (
        result.apply_to(hours, resolution="daily")["value"][0] == result.apply_to(hours, resolution="daily")["value"][1]
    )
    with pytest.raises(ValueError, match="contradicts"):
        result.apply_to(_days(date(2000, 1, 1), date(2000, 2, 1)), resolution="monthly")
    with pytest.raises(ValueError, match="resolution must be"):
        result.apply_to(one, resolution="weekly")  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_empty_and_unknown_stations() -> None:
    """Nothing to do."""
    result = _manual([(2010, 1.1, _SHAPE)])
    empty = _days(date(2000, 1, 1), date(2000, 12, 31)).clear()
    assert result.apply_to(empty).is_empty()
    other = _days(date(2000, 1, 1), date(2000, 12, 31)).with_columns(station_id=pl.lit("Z"))
    with pytest.warns(UserWarning, match="not in the result"):
        assert result.apply_to(other).equals(other)


@pytest.mark.unit
@pytest.mark.parametrize("factors", [[1.0] * 11, [-1.0] * 12, [float("nan")] * 12])
def test_invalid_monthly_factors_raise(factors: list[float]) -> None:
    """For example after editing a saved result."""
    with pytest.raises(ValueError, match="station 'A'"):
        _manual([(2010, 1.1, factors)]).apply_to(_days(date(2000, 1, 1), date(2000, 12, 31)))


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_json_round_trip(estimated: HomogenizationResult, tmp_path: Path) -> None:
    """Monthly factors are saved and loaded."""
    path = tmp_path / "result.json"
    estimated.to_json(path)
    loaded = HomogenizationResult.from_json(path)
    assert loaded == estimated
    data = _days(date(1990, 1, 1), date(1992, 12, 31), 0.0)
    assert loaded.apply_to(data).equals(estimated.apply_to(data))


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------


def _squared_errors(amplitude: float, seed: int) -> tuple[float, float] | None:
    """Return the squared error of station A before its break, with constant and with monthly offsets."""
    data = _network(amplitude, seed=seed, noise=0.5)
    truth = [_offset(m, amplitude) for m in range(1, 13)]
    result = _run(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = result.estimate_monthly(data)
    if len(result.station_results["A"].corrections) != 1:
        return None
    constant = result.station_results["A"].corrections[0].factor
    months = [0.0] * 12
    for c in new.station_results["A"].corrections:
        assert c.monthly_factors is not None
        months = [a + b for a, b in zip(months, c.monthly_factors, strict=True)]
    return (
        sum((constant - t) ** 2 for t in truth),
        sum((m - t) ** 2 for m, t in zip(months, truth, strict=True)),
    )


@pytest.mark.slow
@pytest.mark.parametrize(("amplitude", "limit"), [(0.8, 0.4), (0.0, 1.3)], ids=["strong_cycle", "no_cycle"])
def test_monthly_error_on_simulated_networks(amplitude: float, limit: float) -> None:
    """Far closer to the truth with a seasonal cycle, and not much worse without one."""
    errors = [e for seed in range(100, 120) if (e := _squared_errors(amplitude, seed)) is not None]
    assert len(errors) >= 15
    constant, monthly = (math.sqrt(sum(e[i] for e in errors)) for i in (0, 1))
    assert monthly < limit * constant


# ---------------------------------------------------------------------------
# Parts of the estimator
# ---------------------------------------------------------------------------


def _exact(data: pl.DataFrame, offsets: dict[str, list[tuple[int, float]]]) -> HomogenizationResult:
    """Return a result of temperature data with exactly these annual corrections."""
    detection = rucola.Rucola.from_polars(rucola.compute_annual_means(data)).run(RunConfig(mode="difference"))
    overrides: dict[str, list[tuple[int, float]]] = {sid: [] for sid in _IDS}
    return detection.normalize(NormalizationConfig(overrides=overrides | offsets))


def _add(data: pl.DataFrame, sids: str, when: pl.Expr, amount: float) -> pl.DataFrame:
    """Add `amount` to the values of these stations where `when` holds."""
    hit = pl.col("station_id").is_in(list(sids)) & when
    return data.with_columns(value=pl.when(hit).then(pl.col("value") + amount).otherwise("value"))


@pytest.mark.unit
def test_reference_stations_are_corrected_with_their_own_breaks() -> None:
    """Their uncorrected breaks would look like noise and shrink the cycle."""
    data = _add(_network(noise=0.0), "BCDE", pl.col("date") < date(2005, 1, 1), -5.0)
    result = _exact(data, {"A": [(_BREAK, 0.8)]} | {sid: [(2005, 5.0)] for sid in "BCDE"})
    factors = _correction(result.estimate_monthly(data)).monthly_factors
    assert factors == pytest.approx([_offset(m, 0.8) for m in range(1, 13)], abs=1e-6)


@pytest.mark.unit
def test_cycle_with_two_peaks_a_year_is_recovered() -> None:
    """The second harmonic."""
    cycle = [0.6 * math.cos(4 * math.pi * m / 12) for m in range(12)]
    data = _network(0.0, noise=0.0)
    data = data.join(pl.DataFrame({"m": range(1, 13), "c": cycle}), left_on=pl.col("date").dt.month(), right_on="m")
    hit = (pl.col("station_id") == "A") & (pl.col("date") < date(_BREAK, 1, 1))
    data = data.with_columns(value=pl.when(hit).then(pl.col("value") - pl.col("c")).otherwise("value")).select(
        "station_id", "date", "value"
    )
    factors = _correction(_exact(data, {"A": [(_BREAK, 0.8)]}).estimate_monthly(data)).monthly_factors
    assert factors == pytest.approx([0.8 + c for c in cycle], abs=1e-6)


@pytest.mark.unit
def test_extreme_season_of_one_station_does_not_make_a_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """A warm winter of 8 degrees in a segment of six years is limited."""
    winter = (pl.col("date").dt.year() == 1961) & pl.col("date").dt.month().is_in([12, 1, 2])
    data = _add(_network(0.0, breaks=(1967,)), "A", winter, 8.0)
    result = _exact(data, {"A": [(1967, 0.8)]})

    def largest_deviation() -> float:
        factors = _correction(result.estimate_monthly(data)).monthly_factors
        assert factors is not None
        return max(abs(f - 0.8) for f in factors)

    limited = largest_deviation()
    monkeypatch.setattr("rucola._monthly._OUTLIER_SCALES", math.inf)
    assert limited < 0.25
    assert largest_deviation() > 3 * limited


@pytest.mark.unit
def test_extreme_season_shared_with_the_reference_stations_has_no_effect() -> None:
    """It cancels in the Q-series."""
    data = _network(breaks=(1967,))
    winter = (pl.col("date").dt.year() == 1961) & pl.col("date").dt.month().is_in([12, 1, 2])
    shared = _add(data, _IDS, winter, 8.0)
    result = _exact(data, {"A": [(1967, 0.8)]})
    first, second = (_correction(result.estimate_monthly(d)).monthly_factors for d in (data, shared))
    assert first == pytest.approx(second)


@pytest.mark.unit
def test_break_near_the_end_leaves_the_earlier_corrections_their_cycle() -> None:
    """Two years after the last break are too few to compare with, so the period before it is used."""
    data = _network(breaks=(1981,))
    result = _exact(data, {"A": [(1981, 0.8), (2019, 0.3)]})
    new, message = _one_warning(result, data)
    first, second = new.station_results["A"].corrections
    assert second.monthly_factors is None
    assert "1 of 2 correction(s)" in message
    assert first.monthly_factors == pytest.approx([_offset(m, 0.8) for m in range(1, 13)], abs=0.3)


@pytest.mark.unit
def test_too_few_calendar_months_keep_the_constant_factor(monthly: pl.DataFrame) -> None:
    """Six months with data before the break are not enough."""
    summer = (pl.col("station_id") == "A") & (pl.col("date") < date(_BREAK, 1, 1)) & (pl.col("date").dt.month() > 6)
    result = _exact(monthly, {"A": [(_BREAK, 0.8)]})
    new, message = _one_warning(result, monthly.filter(~summer))
    assert _correction(new).monthly_factors is None
    assert "too few monthly values" in message


@pytest.mark.unit
def test_incomplete_years_are_not_compared_with_the_annual_values(monthly: pl.DataFrame) -> None:
    """Without two winter months, the mean of the others is no annual mean."""
    result = _exact(monthly, {"A": [(_BREAK, 0.8)]})
    gappy = monthly.filter(pl.col("date").dt.month() > 2)
    assert _correction(result.estimate_monthly(gappy)).monthly_factors is not None


@pytest.mark.unit
def test_monthly_ratio_step_is_limited() -> None:
    """At most a factor of 3 between two periods."""
    q: list[float | None] = [0.01, 0.01, 0.01, 1.0, 1.0, 1.0]
    (step,) = _monthly_steps(q, [0, 0, 0, 1, 1, 1], 2, "ratio")
    assert step is not None
    assert step[0] == pytest.approx(1.1)


@pytest.mark.unit
def test_seasonal_deviation_of_a_ratio_is_limited() -> None:
    """A month gets at most a factor of 3 more than the others, in logs."""
    factors = _rescale([3.0] + [0.0] * 11, 0.0, [1.0] * 12, "ratio")
    assert math.log(factors[0] / factors[1]) == pytest.approx(1.1)


@pytest.mark.unit
def test_noisy_month_counts_little() -> None:
    """The cycle is fitted with weights."""
    cycle = [0.5 * math.cos(2 * math.pi * m / 12) for m in range(12)]
    steps: list[tuple[float, float] | None] = [(1.0 + c, 1e-4) for c in cycle]
    steps[3] = (4.0, 100.0)
    assert _seasonal_deviation(steps) == pytest.approx(cycle, abs=0.1)


@pytest.mark.unit
def test_ratio_outliers_are_limited_on_square_roots() -> None:
    """Median and scatter of sqrt(q) are 1.1 and 0.35; on the values themselves the limit would be far lower."""
    q: list[float | None] = [0.25, 0.64, 1.0, 1.44, 2.25, 9.0]
    limited = _limit_outliers(q, [0] * 6, "ratio")
    assert limited[:-1] == q[:-1]
    assert limited[-1] == pytest.approx((1.1 + 3.5 * 1.4826 * 0.35) ** 2)


@pytest.mark.unit
def test_month_with_many_zeros_is_not_limited() -> None:
    """Up to a third of zeros, an extreme value is still moved inwards."""
    third: list[float | None] = [0.0, 0.0, 0.9, 1.0, 1.1, 100.0]
    limited = _limit_outliers(third, [0] * 6, "ratio")[-1]
    assert limited is not None
    assert limited < 100.0
    more: list[float | None] = [0.0, *third]
    assert _limit_outliers(more, [0] * 7, "ratio") == more


@pytest.mark.unit
@pytest.mark.parametrize(("months", "expected"), [(7, 1), (8, 2)])
def test_last_segment_needs_enough_calendar_months(months: int, expected: int) -> None:
    """With too few of them, the segment before it is compared with."""
    segment = [0] * 3 + [1] * 3 + [2] * 3
    full: list[float | None] = [1.0] * 9
    gappy: list[float | None] = [1.0] * 6 + [None] * 3
    assert _compared_segment([full] * months + [gappy] * (12 - months), segment, 2) == expected


# ---------------------------------------------------------------------------
# Ratio mode: totals and means
# ---------------------------------------------------------------------------


def _ratio_result(data: pl.DataFrame, how: str) -> HomogenizationResult:
    """Return a result with one correction of A, its annual series made of totals or means."""
    aggregate = rucola.compute_annual_totals if how == "totals" else rucola.compute_annual_means
    detection = rucola.Rucola.from_polars(aggregate(data)).run()
    overrides: dict[str, list[tuple[int, float]]] = {sid: [] for sid in _IDS}
    overrides["A"] = [(_BREAK, 1.4)]
    return detection.normalize(NormalizationConfig(overrides=overrides))


@pytest.mark.unit
def test_ratio_mode_accepts_annual_means_as_well_as_totals() -> None:
    """For example of wind speed; the factors are the same."""
    data = _network(0.25, ratio=True)
    totals, means = (
        _correction(_ratio_result(data, how).estimate_monthly(data)).monthly_factors for how in ("totals", "means")
    )
    assert totals is not None
    assert means == pytest.approx(totals)
    result = _ratio_result(data, "means")
    corrected = result.apply_to(data)
    with pytest.raises(ValueError, match="already corrected"):
        result.estimate_monthly(corrected)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("how", "factor"),
    [("totals", 1 / 30), ("totals", 0.1), ("totals", 3.0), ("means", 30.0), ("means", 0.3)],
    ids=["daily_averages_for_totals", "totals_tenth", "totals_triple", "totals_of_days_for_means", "means_third"],
)
def test_ratio_data_that_fit_neither_totals_nor_means_raise(how: str, factor: float) -> None:
    """Another unit, or daily averages against totals."""
    data = _network(0.25, ratio=True)
    result = _ratio_result(data, how)
    with pytest.raises(ValueError, match="do not fit the annual series"):
        result.estimate_monthly(data.with_columns(pl.col("value") * factor))
