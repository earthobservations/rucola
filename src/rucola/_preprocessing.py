"""Pre-processing utilities for preparing daily data before homogenization."""

from __future__ import annotations

import warnings
from typing import Literal

import polars as pl

Resolution = Literal["daily", "monthly", "annual"]

_YEAR_MIN, _YEAR_MAX = 1500, 2200
_MONTHS_PER_YEAR = 12
_MIN_RECORDS_FOR_SPACING = 4
_MONTHLY_GAP = (28, 31)  # days between consecutive records
_ANNUAL_GAP = (365, 366)
_TOLERANCE = 1e-9
_SAMPLE_SIZE = 5


# ---------------------------------------------------------------------------
# Input cleaning, shared with `Rucola`
# ---------------------------------------------------------------------------


def _check_columns(df: pl.DataFrame, required: frozenset[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        msg = f"`{name}` is missing required column(s): {sorted(missing)}"
        raise ValueError(msg)


def _clean_values(values: pl.DataFrame) -> pl.DataFrame:
    """Return `values` with NaN in ``value`` as null; reject non-numeric and infinite values."""
    column = values["value"]
    # A column without any data has no meaningful dtype (e.g. an empty CSV column is read as String).
    if column.dtype in (pl.Null, pl.String) and column.null_count() == len(column):
        return values.with_columns(pl.col("value").cast(pl.Float64))
    if not column.dtype.is_numeric():
        msg = f"`values.value` must be numeric, got {column.dtype}. Cast to Float64 before loading."
        raise TypeError(msg)
    if not column.dtype.is_float():
        return values
    infinite = values.filter(pl.col("value").is_infinite())
    if not infinite.is_empty():
        ids = infinite["station_id"].unique().sort().head(_SAMPLE_SIZE).to_list()
        msg = (
            f"`values.value` contains {len(infinite)} infinite value(s), e.g. for station_id(s) {ids}. "
            "Replace them with null or correct them before loading."
        )
        raise ValueError(msg)
    return values.with_columns(pl.col("value").fill_nan(None))


def _parse_dates(dates: pl.Expr) -> pl.Expr:
    """Parse ISO dates (year-month-day) given as text; anything else raises.

    Polars 2 removed the cast from String to Date, so this accepts what that cast accepted in Polars 1,
    including whitespace around the numbers.
    """
    # `to_date` already skips whitespace before a number, but not before a "-" or at the end.
    return dates.cast(pl.String).str.strip_chars_end().str.replace_all(r"\s+-", "-").str.to_date("%Y-%m-%d")


def _clean_dates(values: pl.DataFrame) -> pl.DataFrame:
    """Return `values` with a temporal ``date`` column; integers are read as calendar years."""
    column = values["date"]
    dtype = column.dtype
    if dtype.is_integer():
        implausible = column.filter(~column.is_between(_YEAR_MIN, _YEAR_MAX))
        if not implausible.is_empty():
            msg = (
                f"`values.date` holds integers, which are read as calendar years, but e.g. {implausible[0]} is not "
                f"between {_YEAR_MIN} and {_YEAR_MAX}. Convert the column to Date first; for YYYYMMDD integers: "
                "pl.col('date').cast(pl.String).str.to_date('%Y%m%d')."
            )
            raise ValueError(msg)
        values = values.with_columns(pl.date(pl.col("date"), 1, 1).alias("date"))
    elif dtype.is_float() or dtype.is_decimal():
        msg = f"`values.date` must be a Date, Datetime, string or integer (year) column, got {dtype}."
        raise TypeError(msg)
    elif isinstance(dtype, pl.String | pl.Categorical | pl.Enum):
        values = values.with_columns(_parse_dates(pl.col("date")))
    elif not isinstance(dtype, pl.Date | pl.Datetime):
        values = values.with_columns(pl.col("date").cast(pl.Date))
    nulls = values["date"].null_count()
    if nulls:
        msg = f"`values.date` contains {nulls} missing date(s). Remove these rows before loading."
        raise ValueError(msg)
    return values


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------


def winsorize_outliers(values: pl.DataFrame, *, wet_threshold: float | None = None) -> pl.DataFrame:
    """Trim values above P_out = q_0.75 + 3·IQR per station.

    Implements Eq. 1 from González-Rouco et al. (2001). The extreme value is
    replaced by P_out rather than removed, preserving the event while reducing
    its influence on non-resistant statistics. Only high values are trimmed.

    The paper applies the threshold to **monthly precipitation totals**, one
    threshold per station time series (see :func:`compute_monthly_totals`).
    Daily precipitation is far more skewed, so applying it to daily values
    trims many ordinary heavy-rain days.

    Two rules are not from the paper. By default, zeros of non-negative series
    are left out of the quartiles, which departs from Eq. 1;
    ``wet_threshold=float("-inf")`` reproduces the paper's sample. And a station
    whose IQR is zero is not trimmed.

    Parameters
    ----------
    values :
        Frame with ``station_id`` and ``value`` columns. With a ``parameter``
        column, thresholds are computed per station and parameter.
    wet_threshold :
        Only values strictly greater than this enter q_0.75 and the IQR, so
        that dry periods do not pull the threshold towards zero. ``None``
        (default): 0 for stations without any negative value, otherwise (e.g.
        temperature) all values are used. Pass ``float("-inf")`` to always use
        all values. A negative missing-value code such as -999 must be replaced
        by null first.

    Returns
    -------
    pl.DataFrame
        `values` in the same row order, with NaN in ``value`` turned into null.

    Warns
    -----
    UserWarning
        If the IQR of a station is zero while it has values above q_0.75. Such
        a station is left untrimmed.

    """
    _check_columns(values, frozenset({"station_id", "value"}), "values")
    if wet_threshold is not None and wet_threshold != wet_threshold:  # noqa: PLR0124
        msg = "wet_threshold must not be NaN."
        raise ValueError(msg)
    values = _clean_values(values)
    keys = [c for c in ("station_id", "parameter") if c in values.columns]

    value = pl.col("value")
    if wet_threshold is None:
        floor = pl.when((value < 0).any().over(keys)).then(float("-inf")).otherwise(0.0)
    else:
        floor = pl.lit(wet_threshold)
    sample = pl.when(value > floor).then(value)

    flagged = values.with_columns(sample.alias("_sample")).with_columns(
        pl.col("_sample").quantile(0.75).over(keys).alias("_q75"),
        pl.col("_sample").quantile(0.25).over(keys).alias("_q25"),
    )
    iqr = pl.col("_q75") - pl.col("_q25")

    skipped = flagged.filter((iqr == 0) & (value > pl.col("_q75")))["station_id"].unique().sort()
    if len(skipped):
        warnings.warn(
            f"winsorize_outliers: IQR is 0, nothing trimmed for {len(skipped)} station(s), "
            f"e.g. {skipped.head(_SAMPLE_SIZE).to_list()}.",
            stacklevel=2,
        )

    p_out = pl.col("_q75") + 3 * iqr
    return flagged.with_columns(
        pl.when((iqr > 0) & (value > p_out)).then(p_out).otherwise(value).alias("value"),
    ).drop("_sample", "_q75", "_q25")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _prepare(values: pl.DataFrame, min_coverage: float) -> tuple[pl.DataFrame, list[str], bool]:
    """Validate aggregation input and add ``_day``, ``_year`` and ``_month`` columns.

    Also returns the series keys and whether ``date`` held integer years.
    """
    if not 0.0 <= min_coverage <= 1.0:
        msg = f"min_coverage must be between 0 and 1, got {min_coverage}."
        raise ValueError(msg)
    _check_columns(values, frozenset({"station_id", "date", "value"}), "values")
    years_only = values["date"].dtype.is_integer()
    values = _clean_dates(_clean_values(values))
    keys = [c for c in ("station_id", "parameter") if c in values.columns]
    values = values.with_columns(
        pl.col("date").dt.date().alias("_day") if values["date"].dtype != pl.Date else pl.col("date").alias("_day"),
        pl.col("date").dt.year().alias("_year"),
        pl.col("date").dt.month().alias("_month"),
    )
    if values.select(*keys, "_day").is_duplicated().any():
        msg = (
            "`values` has several records per station and day (sub-daily data or duplicates). "
            "Aggregate to one record per day first."
        )
        raise ValueError(msg)
    return values, keys, years_only


def _names(series: pl.DataFrame) -> list[str]:
    """Return a sample of the station_ids in `series` for messages."""
    return series["station_id"].unique().sort().head(_SAMPLE_SIZE).to_list()


def _detect_resolution(values: pl.DataFrame, keys: list[str], *, years_only: bool) -> pl.DataFrame:
    """Classify each series as daily, monthly or annual from its dates.

    ``_resolution`` is null for a longer series whose spacing fits none of them.
    ``_assumed`` marks short series that are ambiguous and taken to be daily.
    With ``years_only`` (integer input) every series is annual.
    """
    if years_only:
        return values.select(keys).unique().with_columns(_resolution=pl.lit("annual"), _assumed=pl.lit(value=False))

    day = pl.col("_day").dt.day()
    new_year = pl.col("_day").dt.ordinal_day() == 1
    new_years_eve = pl.col("_day").dt.offset_by("1d").dt.ordinal_day() == 1
    gap = pl.col("_gap")
    stats = (
        values.sort(*keys, "_day")
        .with_columns(
            pl.col("_day").diff().over(keys).dt.total_days().alias("_gap"),
            (pl.col("_year") * _MONTHS_PER_YEAR + pl.col("_month")).diff().over(keys).alias("_month_gap"),
        )
        .group_by(keys)
        .agg(
            pl.len().alias("_records"),
            gap.median().alias("_median"),
            gap.min().alias("_min"),
            (pl.struct("_year", "_month").n_unique() == pl.len()).alias("_one_per_month"),
            (pl.col("_year").n_unique() == pl.len()).alias("_one_per_year"),
            (pl.col("_month_gap") == 1).any().alias("_consecutive_months"),
            (new_year.all() | new_years_eve.all()).alias("_year_stamps"),
            ((day == 1).all() | (day == pl.col("_day").dt.month_end().dt.day()).all()).alias("_month_stamps"),
        )
    )
    long = pl.col("_records") >= _MIN_RECORDS_FOR_SPACING
    stats = stats.with_columns(
        pl.when(long & pl.col("_median").is_between(*_MONTHLY_GAP) & pl.col("_one_per_month"))
        .then(pl.lit("monthly"))
        .when(long & pl.col("_median").is_between(*_ANNUAL_GAP) & pl.col("_one_per_year"))
        .then(pl.lit("annual"))
        .when(pl.col("_min") == 1)
        .then(pl.lit("daily"))
        .alias("_resolution"),
    )

    # Two or three records can be told apart by their dates only if nothing in the frame is daily.
    if not (stats["_resolution"] == "daily").any():
        short = ~long & (pl.col("_records") > 1)
        stats = stats.with_columns(
            pl.when(short & pl.col("_year_stamps"))
            .then(pl.lit("annual"))
            .when(short & pl.col("_month_stamps") & pl.col("_consecutive_months"))
            .then(pl.lit("monthly"))
            .otherwise("_resolution")
            .alias("_resolution"),
        )

    # A single record follows the other series if they all agree.
    known = stats["_resolution"].drop_nulls().unique().to_list()
    for resolution, stamps in (("annual", "_year_stamps"), ("monthly", "_month_stamps")):
        if known == [resolution]:
            stats = stats.with_columns(
                pl.when((pl.col("_records") == 1) & pl.col(stamps))
                .then(pl.lit(resolution))
                .otherwise("_resolution")
                .alias("_resolution"),
            )

    assumed = pl.col("_resolution").is_null() & ~long
    return stats.select(
        *keys,
        pl.when(assumed).then(pl.lit("daily")).otherwise("_resolution").alias("_resolution"),
        assumed.alias("_assumed"),
    )


def _aggregate_annual(  # noqa: PLR0913
    values: pl.DataFrame,
    how: Literal["sum", "mean"],
    min_coverage: float,
    *,
    resolution: Resolution | None,
    min_month_coverage: float | None,
    rescale: bool,
) -> pl.DataFrame:
    if resolution not in (None, "daily", "monthly", "annual"):
        msg = f"resolution must be 'daily', 'monthly', 'annual' or None, got {resolution!r}."
        raise ValueError(msg)
    if min_month_coverage is not None and not 0.0 < min_month_coverage <= 1.0:
        msg = f"min_month_coverage must be in (0, 1], got {min_month_coverage}."
        raise ValueError(msg)
    values, keys, years_only = _prepare(values, min_coverage)

    if resolution is None:
        detected = _detect_resolution(values, keys, years_only=years_only)
        unknown = detected.filter(pl.col("_resolution").is_null())
        if not unknown.is_empty():
            msg = (
                f"Cannot tell the resolution of `values` from the dates of station_id(s) {_names(unknown)}. Only "
                "daily, monthly and annual data are supported; pass `resolution` if this is gappy data of one of "
                "these."
            )
            raise ValueError(msg)
        values = values.join(detected, on=keys, how="left", nulls_equal=True)
    else:
        values = values.with_columns(pl.lit(resolution).alias("_resolution"), pl.lit(value=False).alias("_assumed"))

    is_monthly = pl.col("_resolution") == "monthly"
    is_annual = pl.col("_resolution") == "annual"
    for period, condition, columns in (
        ("month", is_monthly, [*keys, "_year", "_month"]),
        ("year", is_annual, [*keys, "_year"]),
    ):
        if values.filter(condition).select(columns).is_duplicated().any():
            msg = f"`values` has several records per station and {period}, which contradicts its resolution."
            raise ValueError(msg)
    if min_month_coverage is not None and not values.filter(is_annual).is_empty():
        msg = "min_month_coverage cannot be applied to annual data."
        raise ValueError(msg)

    year_days = pl.date(pl.col("_year"), 12, 31).dt.ordinal_day()
    month_days = pl.date(pl.col("_year"), pl.col("_month"), 1).dt.month_end().dt.day()
    by_year = [*keys, "_year"]

    months = values.group_by(*by_year, "_month", "_resolution").agg(pl.col("value").count().alias("_n"))
    good_months = (
        months.with_columns(pl.when(is_monthly).then(1).otherwise(month_days).alias("_expected"))
        .group_by(by_year)
        .agg((pl.col("_n") >= (min_month_coverage or 0.0) * pl.col("_expected") - _TOLERANCE).sum().alias("_good"))
    )

    aggregated = (
        values.group_by(*by_year, "_resolution", "_assumed")
        .agg(
            pl.col("value").count().alias("_n"),
            (pl.col("value").sum() if how == "sum" else pl.col("value").mean()).alias("value"),
        )
        .join(good_months, on=by_year, how="left", nulls_equal=True)
        .with_columns(
            pl.when(is_monthly).then(_MONTHS_PER_YEAR).when(is_annual).then(1).otherwise(year_days).alias("_expected"),
        )
    )
    complete = (pl.col("_n") > 0) & (pl.col("_n") >= min_coverage * pl.col("_expected") - _TOLERANCE)
    if min_month_coverage is not None:
        complete = complete & (pl.col("_good") == _MONTHS_PER_YEAR)
    result = pl.col("value") * pl.col("_expected") / pl.col("_n") if rescale else pl.col("value")

    blanked = aggregated.filter(pl.col("_assumed") & ~complete)
    if not blanked.is_empty():
        warnings.warn(
            f"The series of station_id(s) {_names(blanked)} are too short to tell their resolution and were taken "
            "to be daily, so their incomplete years are null. Pass `resolution` if they are monthly or annual.",
            stacklevel=3,
        )

    return (
        aggregated.with_columns(
            pl.when(complete).then(result).alias("value"),
            pl.date(pl.col("_year"), 1, 1).alias("date"),
        )
        .select(*keys, "value", "date")
        .sort(*keys, "date")
    )


def compute_annual_totals(
    values: pl.DataFrame,
    min_coverage: float = 0.8,
    *,
    resolution: Resolution | None = None,
    min_month_coverage: float | None = None,
    rescale: bool = False,
) -> pl.DataFrame:
    """Aggregate daily or monthly values to annual totals (e.g. precipitation).

    Parameters
    ----------
    values :
        Frame with ``station_id``, ``date`` and ``value`` columns, and
        optionally ``parameter``. NaN counts as missing; infinite values are
        rejected. Integer dates are read as years.
    min_coverage :
        Years with a smaller fraction of valid values are set to null. The
        fraction refers to the actual length of the year: 365 or 366 days,
        12 months, or 1 year. A year without any valid value is always null.
    resolution :
        ``"daily"``, ``"monthly"`` or ``"annual"``. ``None`` (default) detects
        it per series (station and parameter):

        - Integer years are always annual.
        - Four or more records are judged by their median spacing: 28-31 days
          with one record per month is monthly, 365-366 days with one per year
          annual, otherwise any consecutive days make it daily. Anything else
          (e.g. weekly, quarterly, or annual data with many missing years)
          raises.
        - Fewer records with consecutive days are daily. If no series in
          `values` is daily, two or three records are annual when all are dated
          1 January (or all 31 December), and monthly when all are month starts
          (or all month ends) and two are in consecutive months.
        - A single record dated like that is annual or monthly if all series
          that could be classified agree on it.
        - Every other short series is ambiguous: it is taken to be daily, with
          a warning if that leaves a year null.
    min_month_coverage :
        If given, every one of the 12 calendar months must have at least this
        fraction of its days (monthly input: a valid value), else the year is
        null. Guards against gaps that are concentrated in one season.
    rescale :
        If ``True``, scale each total by expected / valid count, which removes
        the low bias of incomplete years (assuming the missing part is like the
        rest). ``False`` (default) returns the plain sum of the valid values.

    Returns
    -------
    pl.DataFrame
        One row per station, year (and parameter) with ``date`` set to Jan 1,
        directly usable with ``Rucola``.

    """
    return _aggregate_annual(
        values,
        "sum",
        min_coverage,
        resolution=resolution,
        min_month_coverage=min_month_coverage,
        rescale=rescale,
    )


def compute_annual_means(
    values: pl.DataFrame,
    min_coverage: float = 0.8,
    *,
    resolution: Resolution | None = None,
    min_month_coverage: float | None = None,
) -> pl.DataFrame:
    """Aggregate daily or monthly values to annual means (e.g. temperature).

    The mean is taken over the valid values; monthly values are not weighted by
    month length. Gaps concentrated in one season bias the mean, which
    ``min_month_coverage`` guards against. See
    :func:`compute_annual_totals` for the parameters.
    """
    return _aggregate_annual(
        values,
        "mean",
        min_coverage,
        resolution=resolution,
        min_month_coverage=min_month_coverage,
        rescale=False,
    )


def _aggregate_monthly(
    values: pl.DataFrame,
    how: Literal["sum", "mean"],
    min_coverage: float,
    *,
    rescale: bool,
) -> pl.DataFrame:
    values, keys, years_only = _prepare(values, min_coverage)
    detected = _detect_resolution(values, keys, years_only=years_only)
    coarse = detected.filter(pl.col("_resolution").is_in(["monthly", "annual"]))
    if not coarse.is_empty():
        # Series too short or too irregular to classify do not count either way.
        if detected.filter(pl.col("_resolution") == "daily", ~pl.col("_assumed")).is_empty():
            msg = (
                f"Monthly aggregation needs daily data, but the dates are monthly or annual for station_id(s) "
                f"{_names(coarse)}. Pass such data to compute_annual_totals / compute_annual_means directly."
            )
            raise ValueError(msg)
        warnings.warn(
            f"The dates of station_id(s) {_names(coarse)} look monthly or annual; they are aggregated as daily data, "
            "so months without enough days are null.",
            stacklevel=3,
        )

    expected = pl.date(pl.col("_year"), pl.col("_month"), 1).dt.month_end().dt.day()
    complete = (pl.col("_n") > 0) & (pl.col("_n") >= min_coverage * expected - _TOLERANCE)
    result = pl.col("value") * expected / pl.col("_n") if rescale else pl.col("value")
    aggregated = (
        values.group_by(*keys, "_year", "_month")
        .agg(
            pl.col("value").count().alias("_n"),
            (pl.col("value").sum() if how == "sum" else pl.col("value").mean()).alias("value"),
        )
        .with_columns(
            pl.when(complete).then(result).alias("value"),
            pl.date(pl.col("_year"), pl.col("_month"), 1).alias("date"),
        )
        .select(*keys, "value", "date")
        .sort(*keys, "date")
    )

    unclear = detected.filter(pl.col("_assumed") | pl.col("_resolution").is_null())
    blanked = (
        aggregated.join(unclear, on=keys, how="semi", nulls_equal=True)
        .group_by(keys)
        .agg(pl.col("value").is_null().all().alias("_blank"))
        .filter("_blank")
    )
    if not blanked.is_empty():
        warnings.warn(
            f"Cannot tell the resolution of station_id(s) {_names(blanked)} from their dates; they were aggregated "
            "as daily data and every month is null. Monthly aggregation needs daily data.",
            stacklevel=3,
        )
    return aggregated


def compute_monthly_totals(
    values: pl.DataFrame,
    min_coverage: float = 0.8,
    *,
    rescale: bool = False,
) -> pl.DataFrame:
    """Aggregate daily values to monthly totals (e.g. precipitation).

    Months with a smaller fraction of valid days than ``min_coverage`` are null;
    months without any record are absent. ``rescale=True`` scales each total by
    days in month / valid days. Input as for :func:`compute_annual_totals`, but
    daily only. Series are classified as described there: it raises if some are
    monthly or annual and none is daily by its dates (ambiguous short series do
    not count). If there are daily ones too, the monthly or annual ones are
    treated as daily, with a warning. Series whose resolution cannot be told
    (ambiguous short ones, or other spacings such as weekly) are aggregated as
    daily, so ``min_coverage`` decides which months are null; a warning names
    them if every month is. The result has one row per station, month
    (and parameter), dated to the 1st.
    """
    return _aggregate_monthly(values, "sum", min_coverage, rescale=rescale)


def compute_monthly_means(values: pl.DataFrame, min_coverage: float = 0.8) -> pl.DataFrame:
    """Aggregate daily values to monthly means (e.g. temperature).

    See :func:`compute_monthly_totals`.
    """
    return _aggregate_monthly(values, "mean", min_coverage, rescale=False)
