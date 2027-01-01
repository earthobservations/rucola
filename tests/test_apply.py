"""Tests for HomogenizationResult.apply_to."""

from __future__ import annotations

import math
import random
import warnings
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import rucola
from rucola._algorithms import apply_correction
from rucola._results import CorrectionRecord, HomogenizationResult, StationResult

if TYPE_CHECKING:
    from pathlib import Path

    from rucola._algorithms import CorrectionMode

pytestmark = pytest.mark.unit


def _station(sid: str, corrections: list[tuple[int, float]]) -> StationResult:
    return StationResult(
        station_id=sid,
        group="HC4" if corrections else "H4",
        corrections=[CorrectionRecord(step=4, break_year=y, factor=f) for y, f in corrections],
        neighbors_by_step={},
        annual_original=pl.Series(sid, [1.0]),
        annual_corrected=pl.Series(sid, [1.0]),
        years=pl.Series("year", [2000]),
    )


def _result(mode: CorrectionMode | None = "ratio", **stations: list[tuple[int, float]]) -> HomogenizationResult:
    stations = stations or {"A": [(2000, 2.0), (2005, 3.0)], "B": []}
    return HomogenizationResult({s: _station(s, c) for s, c in stations.items()}, parameter="p", mode=mode)


def _frame(dates: list[Any], values: list[Any] | None = None, sid: str = "A") -> pl.DataFrame:
    return pl.DataFrame({"station_id": [sid] * len(dates), "date": dates, "value": values or [10.0] * len(dates)})


_DAYS = [date(1999, 12, 31), date(2000, 1, 1), date(2004, 12, 31), date(2005, 1, 1)]


@pytest.mark.parametrize(
    ("mode", "expected"), [("ratio", [60.0, 30.0, 30.0, 10.0]), ("difference", [15.0, 13.0, 13.0, 10.0])]
)
def test_corrections_apply_before_each_break(mode: CorrectionMode, expected: list[float]) -> None:
    """Values before a break get its correction, earlier ones both; a break year starts on 1 January."""
    assert _result(mode).apply_to(_frame(_DAYS))["value"].to_list() == expected


def test_columns_row_order_and_nulls_are_preserved() -> None:
    """Only `value` changes; NaN becomes null."""
    values = pl.DataFrame(
        {
            "flag": [1, 2, 3, 4, 5],
            "value": [math.nan, 1.0, None, 0.0, 1.0],
            "station_id": ["A", "B", "A", "A", "A"],
            "date": [date(1990, 1, 1), date(1990, 1, 1), date(1991, 1, 1), date(1992, 1, 1), date(2020, 1, 1)],
        }
    )
    out = _result().apply_to(values)
    assert_frame_equal(out, values.with_columns(value=pl.Series([None, 1.0, None, 0.0, 1.0])))


@pytest.mark.parametrize(("dtype", "expected"), [(pl.Float32, pl.Float32), (pl.Int64, pl.Float64)])
def test_value_dtype(dtype: pl.DataType, expected: pl.DataType) -> None:
    """Float columns keep their type, integers become Float64."""
    values = _frame(_DAYS).with_columns(pl.col("value").cast(dtype))
    assert _result().apply_to(values)["value"].dtype == expected


@pytest.mark.parametrize(
    "dates",
    [
        [1999, 2000, 2004, 2005],
        [str(d) for d in _DAYS],
        [datetime(d.year, d.month, d.day, 23, 59, tzinfo=UTC) for d in _DAYS],
    ],
)
def test_date_types(dates: list[Any]) -> None:
    """Integer years, ISO strings and datetimes are accepted and returned as they were."""
    values = _frame(dates)
    out = _result().apply_to(values)
    assert out["value"].to_list() == [60.0, 30.0, 30.0, 10.0]
    assert out["date"].equals(values["date"])


def test_missing_dates_and_infinite_values_raise() -> None:
    """Input is checked as strictly as by the aggregation functions."""
    with pytest.raises(ValueError, match="missing date"):
        _result().apply_to(_frame([None, date(2000, 1, 1)]))
    with pytest.raises(ValueError, match="infinite"):
        _result().apply_to(_frame(_DAYS[:1], [math.inf]))
    with pytest.raises(ValueError, match="missing required column"):
        _result().apply_to(_frame(_DAYS).drop("date"))


def test_station_ids_of_other_types_match_as_strings() -> None:
    """Numeric station_ids match those of the result, and keep their type."""
    values = _frame(_DAYS[:1]).with_columns(station_id=pl.lit(1))
    result = HomogenizationResult({"1": _station("1", [(2000, 2.0)])}, parameter="p", mode="ratio")
    out = result.apply_to(values)
    assert out["value"].to_list() == [20.0]
    assert out["station_id"].dtype == values["station_id"].dtype


def test_unknown_stations_in_data_warn_and_stay() -> None:
    """Stations without a result are returned unchanged, with a warning."""
    values = _frame(_DAYS[:1], sid="Z")
    with pytest.warns(UserWarning, match=r"not in the result.*'Z'"):
        assert_frame_equal(_result().apply_to(values), values)


def test_stations_missing_from_data_and_without_corrections_are_silent() -> None:
    """Applying to some stations, or to uncorrected ones, is normal use."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _result().apply_to(_frame(_DAYS[:1], sid="B"))["value"].to_list() == [10.0]
        assert _result(B=[]).apply_to(_frame(_DAYS[:1], sid="B"))["value"].to_list() == [10.0]


def test_empty_frame() -> None:
    """An empty frame stays empty."""
    values = _frame(_DAYS).clear()
    assert_frame_equal(_result().apply_to(values), values)


def test_parameters() -> None:
    """One parameter, possibly with nulls, is accepted; several raise."""
    values = _frame(_DAYS[:2]).with_columns(parameter=pl.Series(["p", None]))
    assert _result().apply_to(values)["value"].to_list() == [60.0, 30.0]
    with pytest.raises(ValueError, match="multiple parameters"):
        _result().apply_to(values.with_columns(parameter=pl.Series(["p", "q"])))


def test_break_dates() -> None:
    """A break date is the first uncorrected day."""
    days = [date(2000, 6, 30), date(2000, 7, 1), date(2004, 2, 28), date(2004, 3, 1)]
    break_dates = {"A": {2000: date(2000, 7, 1), 2005: datetime(2004, 3, 1, 12, tzinfo=UTC)}}
    out = _result().apply_to(_frame(days), break_dates=break_dates)
    assert out["value"].to_list() == [60.0, 30.0, 30.0, 10.0]


@pytest.mark.parametrize("day", [date(1999, 1, 1), date(2001, 12, 31)])
def test_break_date_bounds_are_inclusive(day: date) -> None:
    """The year before through the year after the break year is allowed."""
    out = _result().apply_to(_frame([date(1998, 12, 31), day]), break_dates={"A": {2000: day}})
    assert out["value"].to_list() == [60.0, 30.0]


@pytest.mark.parametrize(
    ("break_dates", "error", "match"),
    [
        ({"Z": {2000: date(2000, 1, 1)}}, ValueError, "not in the result"),
        ({"A": {2001: date(2001, 1, 1)}}, ValueError, "no correction with break year 2001"),
        ({"B": {2000: date(2000, 1, 1)}}, ValueError, "no correction"),
        ({"A": {2000: date(1998, 12, 31)}}, ValueError, "not plausible"),
        ({"A": {2000: date(2002, 1, 1)}}, ValueError, "not plausible"),
        ({"A": {2000: "2000-07-01"}}, TypeError, "datetime.date"),
    ],
)
def test_invalid_break_dates(break_dates: dict, error: type[Exception], match: str) -> None:
    """Unknown stations or break years and implausible dates raise."""
    with pytest.raises(error, match=match):
        _result().apply_to(_frame(_DAYS), break_dates=break_dates)


def test_break_dates_out_of_order() -> None:
    """Dates must not reorder or merge the breaks of a station."""
    result = _result(A=[(2000, 2.0), (2001, 3.0)])
    with pytest.raises(ValueError, match="out of order"):
        result.apply_to(_frame(_DAYS), break_dates={"A": {2000: date(2001, 1, 1)}})


@pytest.mark.parametrize(("mode", "factor"), [("ratio", -1.0), ("ratio", math.nan), ("difference", math.inf)])
def test_unusable_factors_raise(mode: CorrectionMode, factor: float) -> None:
    """A negative ratio or a non-finite factor raises."""
    with pytest.raises(ValueError, match="is not a finite"):
        _result(mode, A=[(2000, factor)]).apply_to(_frame(_DAYS))


def test_difference_offsets_are_not_clipped() -> None:
    """Offsets may produce negative values."""
    out = _result("difference", A=[(2000, -20.0)]).apply_to(_frame(_DAYS[:1]))
    assert out["value"].to_list() == [-10.0]


def test_mode_must_be_known_and_consistent() -> None:
    """The mode can only be repeated, not changed."""
    with pytest.raises(ValueError, match="mode must be one of"):
        _result().apply_to(_frame(_DAYS), mode="factor")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="contradicts"):
        _result("ratio").apply_to(_frame(_DAYS), mode="difference")
    assert_frame_equal(_result().apply_to(_frame(_DAYS), mode="ratio"), _result().apply_to(_frame(_DAYS)))


@pytest.mark.parametrize("run_config", [None, {"mode": "difference"}])
def test_result_without_mode_needs_it(run_config: dict | None) -> None:
    """Results of earlier versions load, and apply_to asks for the mode."""
    result = _result(None)
    result.run_config = run_config
    saved = result.to_dict()
    del saved["mode"]  # as written by earlier versions
    loaded = HomogenizationResult.from_dict(saved)
    assert loaded.mode is None
    hint = "run_config records mode='difference'" if run_config else "does not record"
    with pytest.raises(ValueError, match=hint):
        loaded.apply_to(_frame(_DAYS))
    out = loaded.apply_to(_frame(_DAYS), mode="difference")
    assert_frame_equal(out, _result("difference").apply_to(_frame(_DAYS)))
    if run_config:
        with pytest.raises(ValueError, match="contradicts"):
            loaded.apply_to(_frame(_DAYS), mode="ratio")


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_mode_survives_json(mode: CorrectionMode, tmp_path: Path) -> None:
    """The mode is saved with the result."""
    path = tmp_path / "result.json"
    _result(mode).to_json(path)
    assert HomogenizationResult.from_json(path).mode == mode


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_aggregated_corrected_data_is_the_corrected_annual_series(mode: CorrectionMode) -> None:
    """Totals (ratio) and means (difference) of corrected daily and monthly data match run()."""
    rng = random.Random(0)
    break_day = date(2006, 1, 1)
    days = pl.date_range(date(1991, 1, 1), date(2020, 12, 31), "1d", eager=True)
    regional = [rng.gauss(10, 3) for _ in range(30)]
    frames = []
    for sid in "ABCDE":
        level = [regional[d.year - 1991] + rng.gauss(0, 0.3) for d in days.gather_every(365).head(30)]
        daily = [level[d.year - 1991] + rng.uniform(-1, 1) for d in days]
        if sid == "A":
            daily = [
                v if d >= break_day else v * 0.7 if mode == "ratio" else v - 3.0
                for v, d in zip(daily, days, strict=True)
            ]
        frames.append(pl.DataFrame({"station_id": sid, "date": days, "value": daily}))
    daily = pl.concat(frames)
    aggregate_annual = rucola.compute_annual_totals if mode == "ratio" else rucola.compute_annual_means
    aggregate_monthly = rucola.compute_monthly_totals if mode == "ratio" else rucola.compute_monthly_means

    result = rucola.Rucola.from_polars(aggregate_annual(daily)).run(rucola.RunConfig(mode=mode)).normalize()
    assert result.mode == mode
    assert result.station_results["A"].corrections

    # annual_corrected comes from the daily data; unweighted means of months differ slightly,
    # so the other resolutions are compared with the correction of their own aggregate
    monthly, annual = aggregate_monthly(daily), aggregate_annual(daily)
    for data in (daily, monthly, annual):
        before = aggregate_annual(data)
        after = aggregate_annual(result.apply_to(data))
        for sid, station in result.station_results.items():
            got = after.filter(pl.col("station_id") == sid)["value"]
            original = before.filter(pl.col("station_id") == sid)["value"]
            change = station.annual_corrected / station.annual_original
            if mode == "difference":
                change = station.annual_corrected - station.annual_original
            expected = original * change if mode == "ratio" else original + change
            assert got.to_list() == pytest.approx(expected.to_list())
            if data is not monthly:
                assert got.to_list() == pytest.approx(station.annual_corrected.to_list())


@pytest.mark.parametrize("mode", ["ratio", "difference"])
def test_many_overrides_equal_the_annual_correction(mode: CorrectionMode) -> None:
    """Thirty corrections apply in linear time and give what normalize() gives annually."""
    rng = random.Random(1)
    years = list(range(1960, 2001))
    annual = pl.Series("A", [rng.uniform(1, 100) for _ in years])
    pairs = [(year, rng.uniform(0.9, 1.1)) for year in range(1965, 1995)]
    rng.shuffle(pairs)
    detection = rucola.DetectionResult(
        {"A": rucola.StationDetection("A", "H4", annual, annual, pl.Series("year", years))},
        parameter="unspecified",
        mode=mode,
    )
    result = detection.normalize(rucola.NormalizationConfig(overrides={"A": pairs}))
    out = result.apply_to(_frame(years, annual.to_list()))
    assert out["value"].to_list() == pytest.approx(result.station_results["A"].annual_corrected.to_list(), rel=1e-12)


def test_integral_float_break_years() -> None:
    """An override year such as 2000.0 works as in normalize()."""
    result = _result(A=[(2000.0, 2.0), (2005.0, 3.0)])  # ty: ignore[invalid-argument-type]
    assert_frame_equal(result.apply_to(_frame(_DAYS)), _result().apply_to(_frame(_DAYS)))
    out = result.apply_to(_frame(_DAYS), break_dates={"A": {2000: date(2000, 1, 1)}})
    assert_frame_equal(out, _result().apply_to(_frame(_DAYS)))


@pytest.mark.parametrize("year", [2000.5, math.nan, math.inf, 0, 10000, True, "2000"])
def test_invalid_break_years_raise(year: Any) -> None:  # noqa: ANN401
    """The error names the station and the year."""
    with pytest.raises(ValueError, match=r"break year .* of station 'A' is not a year"):
        _result(A=[(year, 2.0)]).apply_to(_frame(_DAYS))


def test_integer_station_ids_in_break_dates() -> None:
    """Integer station_ids are read as strings."""
    result = HomogenizationResult({"1": _station("1", [(2000, 2.0)])}, parameter="p", mode="ratio")
    values = _frame(_DAYS[1:2], sid="1")
    assert result.apply_to(values, break_dates={1: {2000: date(2000, 7, 1)}})["value"].to_list() == [20.0]  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="twice"):
        result.apply_to(values, break_dates={1: {}, "1": {}})  # ty: ignore[invalid-argument-type]


def _annual_result(mode: CorrectionMode, original: list[float | None], factor: float) -> HomogenizationResult:
    """Build a result without a stored mode whose annual series were corrected in `mode`."""
    years = pl.Series("year", range(1998, 1998 + len(original)))
    series = pl.Series("A", original, dtype=pl.Float64)
    station = _station("A", [(2000, factor)])
    station.annual_original, station.years = series, years
    station.annual_corrected = apply_correction(series, years, 2000, factor, mode)
    return HomogenizationResult({"A": station}, parameter="p")


@pytest.mark.parametrize(("right", "wrong"), [("ratio", "difference"), ("difference", "ratio")])
def test_wrong_mode_is_detected_from_the_annual_series(right: CorrectionMode, wrong: CorrectionMode) -> None:
    """For a result without a stored mode, the annual series decide."""
    result = _annual_result(right, [5.0, None, 7.0], 1.5)
    result.apply_to(_frame(_DAYS), mode=right)
    with pytest.raises(ValueError, match=f"only with mode={right!r}"):
        result.apply_to(_frame(_DAYS), mode=wrong)


@pytest.mark.parametrize("original", [[], [None, None], [0.0, 0.0]])
def test_mode_that_cannot_be_checked_is_accepted(original: list[float | None]) -> None:
    """Without data that tells the modes apart, or that either explains, any mode is accepted."""
    result = _annual_result("ratio", original, 1.0 if original == [0.0, 0.0] else 1.5)
    if original == [0.0, 0.0]:
        result.station_results["A"].annual_corrected = pl.Series("A", [9.0, 9.0])
    result.apply_to(_frame(_DAYS), mode="ratio")
    result.apply_to(_frame(_DAYS), mode="difference")
    result.station_results["A"].years = pl.Series("year", [1998, 1999, 2000])
    result.apply_to(_frame(_DAYS), mode="difference")


def test_other_parameter_warns() -> None:
    """A parameter that differs from the result's label warns; dropping the column avoids it."""
    values = _frame(_DAYS).with_columns(parameter=pl.lit("q"))
    with pytest.warns(UserWarning, match=r"'p'.*'q'.*drop\('parameter'\)"):
        out = _result().apply_to(values)
    assert out["value"].to_list() == [60.0, 30.0, 30.0, 10.0]
    result = _result()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result.apply_to(values.drop("parameter"))
        result.parameter = "unspecified"
        result.apply_to(values)


def test_lazy_frame_raises() -> None:
    """The error says what to do."""
    with pytest.raises(TypeError, match=r"\.collect\(\)"):
        _result().apply_to(_frame(_DAYS).lazy())  # ty: ignore[invalid-argument-type]
