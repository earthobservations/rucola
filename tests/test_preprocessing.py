"""Tests for rucola.preprocessing — winsorization and annual aggregation."""

from __future__ import annotations

import warnings
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import rucola
from rucola._preprocessing import (
    compute_annual_means,
    compute_annual_totals,
    compute_monthly_means,
    compute_monthly_totals,
    winsorize_outliers,
)

pytestmark = pytest.mark.unit

_OUTLIER = 1_000_000.0
_JULY = 7
BERLIN = ZoneInfo("Europe/Berlin")


def test_winsorize_clips_extreme_outlier() -> None:
    """An extreme outlier is clipped to the P_out threshold."""
    values = pl.DataFrame({"station_id": ["S1"] * 10, "value": [*[90.0 + i for i in range(9)], _OUTLIER]})
    result = winsorize_outliers(values)
    max_val = result["value"].max()
    assert isinstance(max_val, float)
    assert max_val < _OUTLIER


def test_winsorize_preserves_normal_values() -> None:
    """Values within the normal range are unchanged by winsorization."""
    values = pl.DataFrame({"station_id": ["S1"] * 4, "value": [80.0, 90.0, 100.0, 110.0]})
    result = winsorize_outliers(values)
    assert result["value"].to_list() == pytest.approx([80.0, 90.0, 100.0, 110.0])


def test_compute_annual_totals_sums_within_year() -> None:
    """Two observations in the same year are summed into a single annual total."""
    values = pl.DataFrame(
        {
            "station_id": ["S1"] * 3,
            "date": [date(2000, 1, 1), date(2000, 7, 1), date(2001, 1, 1)],
            "value": [100.0, 200.0, 50.0],
            "parameter": ["p"] * 3,
        }
    )
    result = compute_annual_totals(values, min_coverage=0.0).sort("date")
    assert result["value"][0] == pytest.approx(300.0)
    assert result["value"][1] == pytest.approx(50.0)


def test_compute_annual_totals_nulls_insufficient_coverage() -> None:
    """A year with fewer observations than min_coverage * 365 is set to null."""
    values = pl.DataFrame(
        {
            "station_id": ["S1"],
            "date": [date(2000, 6, 1)],
            "value": [500.0],
            "parameter": ["p"],
        }
    )
    result = compute_annual_totals(values, min_coverage=0.8)
    assert result["value"][0] is None


def test_compute_annual_totals_date_is_jan1() -> None:
    """Annual totals are stamped with January 1 of the aggregated year."""
    values = pl.DataFrame(
        {
            "station_id": ["S1"],
            "date": [date(2000, 6, 1)],
            "value": [500.0],
            "parameter": ["p"],
        }
    )
    result = compute_annual_totals(values, min_coverage=0.0)
    assert result["date"][0] == date(2000, 1, 1)


def test_compute_annual_means_averages_within_year() -> None:
    """Two observations in the same year are averaged into a single annual mean."""
    values = pl.DataFrame(
        {
            "station_id": ["S1"] * 2,
            "date": [date(2000, 1, 1), date(2000, 7, 1)],
            "value": [100.0, 200.0],
            "parameter": ["p"] * 2,
        }
    )
    result = compute_annual_means(values, min_coverage=0.0)
    assert result["value"][0] == pytest.approx(150.0)


# ── winsorize: dry and non-precipitation data ───────────────────────────────


def _frame(values: list[float | None]) -> pl.DataFrame:
    return pl.DataFrame({"station_id": ["S1"] * len(values), "value": values}, strict=False)


def test_winsorize_keeps_rain_at_dry_station() -> None:
    """10 mm every fifth day survives winsorization."""
    values = _frame([10.0 if i % 5 == 0 else 0.0 for i in range(365)])
    assert_frame_equal(winsorize_outliers(values), values)


def test_winsorize_warns_and_keeps_values_when_iqr_is_zero() -> None:
    """A degenerate IQR does not trim everything above the typical value."""
    values = _frame([100.0] * 9 + [_OUTLIER])
    with pytest.warns(UserWarning, match="IQR is 0"):
        result = winsorize_outliers(values)
    assert_frame_equal(result, values)


def test_winsorize_threshold_ignores_dry_periods() -> None:
    """Zeros do not lower the threshold of a mostly dry station."""
    wet = [2.0, 3.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    values = _frame([0.0] * 17 + wet)
    assert_frame_equal(winsorize_outliers(values), values)
    old = winsorize_outliers(values, wet_threshold=float("-inf"))
    assert old["value"].sum() < sum(wet)


def test_winsorize_uses_all_values_when_negative_values_occur() -> None:
    """With negative values (e.g. temperature) zeros stay in the sample."""
    values = _frame([-1.0] + [0.0] * 8 + [1.0, 2.0, 3.0, 4.0, 100.0])
    result = winsorize_outliers(values)
    assert_frame_equal(result, winsorize_outliers(values, wet_threshold=float("-inf")))
    assert result["value"][-1] < values["value"][-1]


def test_winsorize_keeps_row_order_and_treats_nan_as_missing() -> None:
    """Row order is preserved, NaN becomes null and the input is untouched."""
    values = pl.DataFrame({"station_id": ["B", "A"] * 4, "value": [1.0, 2.0, float("nan"), 3.0, 4.0, 5.0, 6.0, 7.0]})
    before = values.clone()
    result = winsorize_outliers(values)
    assert result["station_id"].to_list() == before["station_id"].to_list()
    assert result["value"][2] is None
    assert_frame_equal(values, before)


@pytest.mark.parametrize("values", [_frame([None, None]), _frame([1.0]).clear()], ids=["all-null", "empty"])
def test_winsorize_without_data(values: pl.DataFrame) -> None:
    """All-null and empty input pass through."""
    assert winsorize_outliers(values).height == values.height


# ── aggregation ─────────────────────────────────────────────────────────────


def _series(start: date, end: date, interval: str = "1d", value: float | None = 2.0) -> pl.DataFrame:
    dates = pl.date_range(start, end, interval, eager=True)
    return pl.DataFrame({"station_id": "S1", "date": dates, "value": pl.Series([value] * len(dates), dtype=pl.Float64)})


@pytest.mark.parametrize("aggregate", [compute_annual_totals, compute_annual_means])
def test_aggregation_without_parameter_column(aggregate: Any) -> None:  # noqa: ANN401
    """The parameter column is optional."""
    result = aggregate(_series(date(2001, 1, 1), date(2001, 12, 31)))
    assert result.columns == ["station_id", "value", "date"]
    assert result["value"][0] is not None


def test_coverage_uses_leap_year_length() -> None:
    """365 valid days are complete in 2001 but not in 2000."""
    values = _series(date(2000, 1, 1), date(2001, 12, 31)).filter(pl.col("date") != date(2000, 3, 1))
    result = compute_annual_totals(values, min_coverage=1.0)
    assert result["value"].to_list() == [None, 730.0]


def test_rescale_is_opt_in() -> None:
    """Incomplete totals are plain sums unless rescaled."""
    values = _series(date(2001, 1, 1), date(2001, 10, 27))  # 300 days
    assert compute_annual_totals(values)["value"][0] == pytest.approx(600.0)
    assert compute_annual_totals(values, rescale=True)["value"][0] == pytest.approx(730.0)


def test_min_month_coverage_rejects_seasonal_gap() -> None:
    """A missing month fails the per-month rule despite 90 % annual coverage."""
    values = _series(date(2001, 1, 1), date(2001, 12, 31)).filter(pl.col("date").dt.month() != _JULY)
    assert compute_annual_means(values)["value"][0] == pytest.approx(2.0)
    assert compute_annual_means(values, min_month_coverage=0.5)["value"][0] is None


@pytest.mark.parametrize("resolution", [None, "monthly"])
def test_monthly_input(resolution: Any) -> None:  # noqa: ANN401
    """Complete monthly data gives a value for every year."""
    values = _series(date(2000, 1, 1), date(2001, 12, 1), "1mo")
    result = compute_annual_totals(values, resolution=resolution, min_month_coverage=1.0)
    assert result["value"].to_list() == [24.0, 24.0]


def test_annual_input() -> None:
    """Annual data passes through."""
    values = _series(date(2000, 1, 1), date(2005, 1, 1), "1y")
    assert compute_annual_totals(values)["value"].to_list() == [2.0] * 6


def test_weekly_input_raises() -> None:
    """Unsupported resolutions are rejected, not turned into nulls."""
    with pytest.raises(ValueError, match="resolution"):
        compute_annual_totals(_series(date(2000, 1, 1), date(2000, 12, 31), "1w"))


def test_sub_daily_input_raises() -> None:
    """Several records per day are rejected."""
    values = pl.DataFrame(
        {
            "station_id": ["S1"] * 2,
            "date": [datetime(2000, 1, 1, 0, tzinfo=UTC), datetime(2000, 1, 1, 12, tzinfo=UTC)],
            "value": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="per station and day"):
        compute_annual_totals(values)


def test_time_zone_aware_datetimes_use_local_year() -> None:
    """Days and years are those of the column's time zone, also across DST changes."""
    dates = pl.datetime_range(
        datetime(2001, 1, 1, tzinfo=BERLIN),
        datetime(2001, 12, 31, tzinfo=BERLIN),
        "1d",
        time_zone="Europe/Berlin",
        eager=True,
    )
    values = pl.DataFrame({"station_id": "S1", "date": dates, "value": 1.0})
    result = compute_annual_totals(values, min_coverage=1.0)
    assert result["date"].to_list() == [date(2001, 1, 1)]
    assert result["value"][0] == pytest.approx(365.0)


@pytest.mark.parametrize("aggregate", [compute_annual_totals, compute_annual_means])
def test_nan_is_missing_in_aggregation(aggregate: Any) -> None:  # noqa: ANN401
    """A NaN does not turn the year into NaN."""
    values = _series(date(2001, 1, 1), date(2001, 12, 31)).with_columns(
        pl.when(pl.col("date") == date(2001, 5, 1)).then(float("nan")).otherwise("value").alias("value")
    )
    expected = 728.0 if aggregate is compute_annual_totals else 2.0
    assert aggregate(values)["value"][0] == pytest.approx(expected)


def test_infinite_value_raises_in_helpers() -> None:
    """Infinite values are rejected."""
    with pytest.raises(ValueError, match="infinite"):
        compute_annual_totals(_series(date(2001, 1, 1), date(2001, 1, 5), value=float("inf")))


@pytest.mark.parametrize("aggregate", [compute_annual_totals, compute_annual_means])
def test_all_null_year_is_null(aggregate: Any) -> None:  # noqa: ANN401
    """A year without data is null, not zero, even without a coverage requirement."""
    values = _series(date(2001, 1, 1), date(2001, 12, 31), value=None)
    assert aggregate(values, min_coverage=0.0)["value"].to_list() == [None]


@pytest.mark.parametrize(
    "aggregate", [compute_annual_totals, compute_annual_means, compute_monthly_totals, compute_monthly_means]
)
def test_aggregation_of_empty_input(aggregate: Any) -> None:  # noqa: ANN401
    """Empty input gives empty output."""
    result = aggregate(_series(date(2001, 1, 1), date(2001, 1, 2)).clear())
    assert result.is_empty()
    assert result.columns == ["station_id", "value", "date"]


def test_monthly_totals() -> None:
    """Monthly coverage uses the length of the month; rescaling is opt-in."""
    values = _series(date(2000, 1, 1), date(2000, 2, 28))  # February 2000 lacks the 29th
    assert compute_monthly_totals(values, min_coverage=1.0)["value"].to_list() == [62.0, None]
    assert compute_monthly_totals(values, rescale=True)["value"].to_list() == pytest.approx([62.0, 58.0])
    assert compute_monthly_means(values)["value"].to_list() == pytest.approx([2.0, 2.0])


def test_monthly_totals_reject_monthly_input() -> None:
    """Monthly input cannot be aggregated to months again."""
    with pytest.raises(ValueError, match="daily"):
        compute_monthly_totals(_series(date(2000, 1, 1), date(2000, 12, 1), "1mo"))


def test_public_module() -> None:
    """The helpers are public and identical from all import paths."""
    assert rucola.preprocessing.winsorize_outliers is winsorize_outliers
    assert rucola.compute_annual_totals is compute_annual_totals
    assert rucola.compute_monthly_means is compute_monthly_means


# ── per-series statistics and resolution detection ──────────────────────────


def _stations(**series: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(frame.with_columns(station_id=pl.lit(sid)) for sid, frame in series.items())


def _dated(*days: date) -> pl.DataFrame:
    return pl.DataFrame({"station_id": "S1", "date": list(days), "value": [2.0] * len(days)})


@pytest.mark.parametrize("key", ["station_id", "parameter"])
def test_winsorize_thresholds_are_per_series(key: str) -> None:
    """Each station and each parameter gets its own q75 and q25."""
    low = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0]
    high = [500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0, 9000.0]
    frames = [
        pl.DataFrame({"station_id": "S1", "parameter": "p", "value": data}).with_columns(pl.lit(name).alias(key))
        for name, data in (("a", low), ("b", high))
    ]
    separate = pl.concat(winsorize_outliers(frame) for frame in frames)
    assert separate["value"].to_list()[8::9] == [19.0, 2300.0]
    assert_frame_equal(winsorize_outliers(pl.concat(frames)), separate)


def test_winsorize_rejects_nan_threshold() -> None:
    """NaN is not a threshold."""
    with pytest.raises(ValueError, match="wet_threshold"):
        winsorize_outliers(_frame([1.0]), wet_threshold=float("nan"))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_coverage": -0.1}, "min_coverage"),
        ({"min_coverage": 1.1}, "min_coverage"),
        ({"min_month_coverage": 0.0}, "min_month_coverage"),
        ({"min_month_coverage": 1.1}, "min_month_coverage"),
        ({"resolution": "weekly"}, "resolution must be"),
    ],
)
def test_invalid_aggregation_arguments(kwargs: dict[str, Any], message: str) -> None:
    """Out-of-range arguments are rejected."""
    with pytest.raises(ValueError, match=message):
        compute_annual_totals(_series(date(2001, 1, 1), date(2001, 1, 5)), **kwargs)


@pytest.mark.parametrize(("resolution", "period"), [("monthly", "month"), ("annual", "year")])
def test_resolution_contradicting_the_data_raises(resolution: Any, period: str) -> None:  # noqa: ANN401
    """Two records in one month or year cannot be monthly or annual data."""
    values = _series(date(2001, 1, 1), date(2001, 1, 2))
    with pytest.raises(ValueError, match=f"per station and {period}"):
        compute_annual_totals(values, resolution=resolution)


def test_series_with_two_records_in_a_month_is_not_monthly() -> None:
    """A median spacing of a month is not enough if a month holds two records."""
    values = _dated(date(2001, 1, 15), date(2001, 2, 14), date(2001, 3, 16), date(2001, 4, 15), date(2001, 4, 16))
    assert compute_annual_totals(values, min_coverage=0.0)["value"].to_list() == [10.0]


@pytest.mark.parametrize("missing", [date(2001, 1, 15), date(2000, 2, 29)])
def test_min_month_coverage_uses_month_length(missing: date) -> None:
    """A long month (or leap February) missing a day is incomplete."""
    year = missing.year
    values = _series(date(year, 1, 1), date(year, 12, 31)).filter(pl.col("date") != missing)
    assert compute_annual_totals(values, min_month_coverage=1.0)["value"].to_list() == [None]


@pytest.mark.parametrize(
    "days",
    [
        (date(2000, 1, 1), date(2001, 1, 1)),
        (date(2000, 1, 1), date(2001, 1, 1), date(2004, 1, 1)),
        (date(2000, 12, 31), date(2003, 12, 31)),
    ],
)
def test_short_annual_input_is_recognised(days: tuple[date, ...]) -> None:
    """A few records on 1 January or on 31 December are annual."""
    assert compute_annual_totals(_dated(*days))["value"].to_list() == [2.0] * len(days)


@pytest.mark.parametrize("other", [date(2005, 1, 1), date(2002, 1, 1)])
def test_single_year_station_follows_annual_stations(other: date) -> None:
    """A station with one annual record beside longer ones keeps its value."""
    values = _stations(long=_series(date(2000, 1, 1), other, "1y"), short=_dated(date(2000, 1, 1)))
    result = compute_annual_totals(values)
    assert result.filter(pl.col("station_id") == "short")["value"].to_list() == [2.0]


def test_short_monthly_input_is_recognised() -> None:
    """A short monthly series is judged by its months, not by days."""
    values = _series(date(2001, 1, 1), date(2001, 3, 1), "1mo")
    assert compute_annual_totals(values, min_coverage=0.25)["value"].to_list() == [6.0]


@pytest.mark.parametrize(
    "days",
    [
        (date(2000, 1, 1),),
        (date(2000, 1, 15), date(2000, 2, 15)),
        (date(2000, 3, 15), date(2001, 3, 15)),  # two daily readings a year apart
        (date(2000, 1, 1), date(2001, 12, 31)),  # mixed year stamps
        (date(2000, 1, 1), date(2000, 4, 1), date(2000, 7, 1)),  # quarterly
        (date(2000, 1, 1), date(2000, 7, 1)),  # half-yearly
        (date(2000, 1, 1), date(2000, 2, 29)),  # mixed month stamps
    ],
)
def test_unclear_short_series_warns_when_blanked(days: tuple[date, ...]) -> None:
    """A series too short to classify is not nulled silently."""
    with pytest.warns(UserWarning, match="too short"):
        result = compute_annual_totals(_dated(*days))
    assert result["value"].null_count() == result.height


@pytest.mark.parametrize(
    "days",
    [
        (date(2001, 1, 1), date(2001, 2, 1)),
        (date(2001, 1, 31), date(2001, 2, 28)),
        (date(2001, 1, 1), date(2001, 6, 1), date(2001, 7, 1)),
    ],
)
def test_short_month_stamped_input_is_monthly(days: tuple[date, ...]) -> None:
    """Month starts or ends with two consecutive months are monthly."""
    result = compute_annual_totals(_dated(*days), min_coverage=0.1)
    assert result["value"].to_list() == [2.0 * len(days)]


@pytest.mark.parametrize("interval", ["3mo", "2mo", "6mo", "1w"])
def test_longer_series_of_other_spacing_raises(interval: str) -> None:
    """The dates' stamps do not turn quarterly and similar data into monthly data."""
    with pytest.raises(ValueError, match="resolution"):
        compute_annual_totals(_series(date(2000, 1, 1), date(2002, 1, 1), interval), min_coverage=0.1, rescale=True)


@pytest.mark.parametrize("stamp", [(1, 1), (12, 31)])
def test_short_series_beside_daily_data_are_not_guessed(stamp: tuple[int, int]) -> None:
    """With a daily station in the frame, a stamped pair and a single record stay null."""
    month, day = stamp
    values = _stations(
        daily=_series(date(2001, 1, 1), date(2001, 12, 31)),
        pair=_dated(date(2000, month, day), date(2001, month, day)),
        single=_dated(date(2001, month, day)),
    )
    with pytest.warns(UserWarning, match=r"\['pair', 'single'\]"):
        result = compute_annual_totals(values)
    assert result.filter(pl.col("station_id") != "daily")["value"].to_list() == [None] * 3
    assert result.filter(pl.col("station_id") == "daily")["value"].to_list() == [730.0]


@pytest.mark.parametrize("day", [date(2001, 3, 1), date(2001, 3, 31)])
def test_single_record_follows_monthly_stations(day: date) -> None:
    """A single month beside monthly stations is one month, not one day."""
    values = _stations(long=_series(date(2001, 1, 1), date(2001, 6, 1), "1mo"), single=_dated(day))
    result = compute_annual_totals(values, min_coverage=0.05)
    assert result.filter(pl.col("station_id") == "single")["value"].to_list() == [2.0]


def test_single_record_is_not_guessed_when_stations_disagree() -> None:
    """Annual and monthly stations give a single record nothing to follow."""
    values = _stations(
        monthly=_series(date(2001, 1, 1), date(2001, 6, 1), "1mo"),
        annual=_series(date(2000, 1, 1), date(2004, 1, 1), "1y"),
        single=_dated(date(2001, 1, 1)),
    )
    with pytest.warns(UserWarning, match=r"\['single'\]"):
        result = compute_annual_totals(values, min_coverage=0.05)
    assert result.filter(pl.col("station_id") == "single")["value"].to_list() == [None]


def test_integer_years_are_always_annual() -> None:
    """Integer input needs no guessing, however gappy it is."""
    years = [2000, 2002, 2004, 2006, 2003]
    values = pl.DataFrame({"station_id": ["a"] * 4 + ["b"], "date": years, "value": [5.0] * 5})
    assert compute_annual_totals(values)["value"].to_list() == [5.0] * 5
    with pytest.raises(ValueError, match="daily data"):
        compute_monthly_totals(values)


def test_gappy_annual_dates_are_not_judged_by_their_stamps() -> None:
    """From four records on only the spacing counts."""
    with pytest.raises(ValueError, match="resolution"):
        compute_annual_totals(_dated(date(2000, 1, 1), date(2002, 1, 1), date(2004, 1, 1), date(2006, 1, 1)))


def test_no_warning_if_an_assumed_series_loses_nothing() -> None:
    """The warning is about nulled years only."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = compute_annual_totals(_dated(date(2000, 3, 15)), min_coverage=0.0)
    assert result["value"].to_list() == [2.0]


def test_ambiguous_series_do_not_count_as_daily_for_monthly_totals() -> None:
    """A monthly station beside an ambiguous one is still monthly input."""
    values = _stations(monthly=_series(date(2001, 1, 1), date(2001, 6, 1), "1mo"), odd=_dated(date(2001, 3, 15)))
    with pytest.raises(ValueError, match=r"\['monthly'\]"):
        compute_monthly_totals(values)


def test_min_month_coverage_on_annual_data_raises() -> None:
    """Annual values have no months to check."""
    with pytest.raises(ValueError, match="annual data"):
        compute_annual_totals(_series(date(2000, 1, 1), date(2005, 1, 1), "1y"), min_month_coverage=0.5)


def test_monthly_totals_of_sparse_daily_data() -> None:
    """Every other day is valid daily input."""
    values = _series(date(2001, 1, 1), date(2001, 3, 31), "2d")
    assert compute_monthly_totals(values, min_coverage=0.4)["value"].null_count() == 0


def test_monthly_station_does_not_block_daily_stations() -> None:
    """A station that looks monthly is nulled and named; the others are aggregated."""
    values = _stations(
        daily=_series(date(2001, 1, 1), date(2001, 4, 30)),
        sparse=_series(date(2001, 1, 1), date(2001, 4, 1), "1mo"),
    )
    with pytest.warns(UserWarning, match="sparse"):
        result = compute_monthly_totals(values)
    assert result.filter(pl.col("station_id") == "daily")["value"].to_list() == [62.0, 56.0, 62.0, 60.0]
    assert result.filter(pl.col("station_id") == "sparse")["value"].to_list() == [None] * 4


def test_monthly_totals_name_the_monthly_stations() -> None:
    """Input that is monthly as a whole raises and says where."""
    values = _stations(
        monthly=_series(date(2001, 1, 1), date(2001, 6, 1), "1mo"),
        single=_dated(date(2001, 1, 1)),
    )
    with pytest.raises(ValueError, match=r"monthly.*compute_annual_totals"):
        compute_monthly_totals(values)


def test_two_records_in_a_year_are_not_annual() -> None:
    """A median spacing of a year is not enough if a year holds two records."""
    values = _dated(date(2000, 1, 1), date(2000, 1, 2), date(2001, 1, 1), date(2002, 1, 1), date(2003, 1, 1))
    result = compute_annual_totals(values, min_coverage=0.0)
    assert result["value"].to_list() == [4.0, 2.0, 2.0, 2.0]


@pytest.mark.parametrize("aggregate", [compute_monthly_totals, compute_monthly_means])
@pytest.mark.parametrize(
    "values",
    [_series(date(2001, 1, 1), date(2001, 6, 30), "1w"), _dated(date(2001, 3, 15), date(2001, 9, 15))],
    ids=["weekly", "ambiguous"],
)
def test_monthly_warns_if_an_unclassifiable_series_is_all_null(aggregate: Any, values: pl.DataFrame) -> None:  # noqa: ANN401
    """Weekly or ambiguous dates are not nulled silently, also beside daily stations."""
    frame = _stations(daily=_series(date(2001, 1, 1), date(2001, 3, 31)), odd=values)
    with pytest.warns(UserWarning, match=r"\['odd'\].*every month is null"):
        result = aggregate(frame)
    assert result.filter(pl.col("station_id") == "odd")["value"].is_null().all()


@pytest.mark.parametrize(
    ("values", "min_coverage"),
    [
        (_series(date(2001, 1, 1), date(2001, 3, 31), "1d").filter(pl.col("date").dt.day() < _JULY), 0.8),
        (_series(date(2001, 1, 1), date(2001, 6, 30), "1w"), 0.15),  # some months null
    ],
    ids=["gappy-daily", "weekly-with-values"],
)
def test_monthly_does_not_warn_without_cause(values: pl.DataFrame, min_coverage: float) -> None:
    """No warning for daily data with gaps, or if any month has a value."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compute_monthly_totals(values, min_coverage=min_coverage)
