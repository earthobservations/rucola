# Correcting daily and monthly data

Breaks are detected on annual series, but most analyses need the daily or monthly values.
[`HomogenizationResult.apply_to`][rucola.HomogenizationResult.apply_to] applies the corrections of each station
to them.

## Example

Station A records 25 % too little before 1 July 2006:

```python
import random
from datetime import date

import polars as pl
import rucola

rng = random.Random(0)
days = pl.date_range(date(1991, 1, 1), date(2020, 12, 31), "1d", eager=True)
regional = [rng.expovariate(0.2) if rng.random() < 0.45 else 0.0 for _ in days]
daily = pl.concat(
    pl.DataFrame({"station_id": sid, "date": days, "value": [v * rng.uniform(0.2, 1.8) for v in regional]})
    for sid in "ABCDEF"
)
too_low = (pl.col("station_id") == "A") & (pl.col("date") < date(2006, 7, 1))
daily = daily.with_columns(pl.when(too_low).then(pl.col("value") * 0.75).otherwise("value").alias("value"))

# Detect and correct on the annual series
annual = rucola.compute_annual_totals(daily)
result = rucola.Rucola.from_polars(annual).run().normalize()

# Everything before 1 January of the break year
corrected = result.apply_to(daily)

# Station metadata knows the day: the instrument was replaced on 1 July 2006
(break_year,) = result.station_results["A"].break_years
corrected = result.apply_to(daily, break_dates={"A": {break_year: date(2006, 7, 1)}})
```

The returned frame has the columns and row order of the input; only `value` changes.

## What is applied

- Each correction applies to every value dated before its break: in ratio mode the value is multiplied by the
  factor, in difference mode the offset is added. Values between two breaks get the later correction only,
  earlier values both.
- The factor is the same all year, unless you [estimate monthly factors](#monthly-factors).
- A break in year Y applies to everything before 1 January Y. Values from then on, also after the end of the
  annual series, are unchanged; values before its start are corrected like the first years.
- The correction mode is stored in the result (`result.mode`). Results saved by rucola 0.1.0 do not have it:
  pass `mode="ratio"` or `mode="difference"`, whichever `run()` used. A mode that does not match the corrected
  annual series raises.

## Exact break dates

The annual series only gives a year, and the detected year can itself be off. If station metadata has the date
of a relocation or instrument change, pass it as `break_dates={station_id: {break_year: date}}`:

- The date is the first day *after* the change: only earlier values are corrected.
- It must lie between 1 January of the year before the break year and 31 December of the year after it.
- The breaks of a station must stay in the same order.
- Station and break year must be in the result (see `result.corrections`).

The factor is not estimated again for the new date. A monthly or annual value is corrected as a whole if its
`date` is before the break date; with months dated on their first day, the month of a mid-month change is
corrected entirely.

## Which data to pass

Pass the data behind the annual series, of one parameter. If the result has a parameter label and the data's
`parameter` column names another one, a warning is issued. Stations that the result does not hold, for example
after `RunConfig(station_ids=[...])`, are returned unchanged with a warning. Stations without corrections,
including `UNTESTABLE` and `INSUFFICIENT_DATA` ones, are unchanged too, which does not mean that they are
homogeneous. Missing values (null or NaN) stay missing and are returned as null.

`apply_to` neither winsorizes nor aggregates. The annual values of the corrected data equal
`annual_corrected` if they are aggregated the same way as the input of `run()`, with breaks on 1 January:
totals for ratio mode, means for difference mode. [Monthly factors](#agreement-with-the-annual-series) keep this
only in part. If you winsorized before aggregating, pass the winsorized
data for that equality, or the raw data to keep the extremes; they are then scaled like all other values.

## Precipitation and other non-negative values

Ratio factors are not negative, so no value turns negative and zeros stay zero. Difference offsets can produce
negative values and are not clipped, so use ratio mode for quantities that cannot be negative.

In difference mode the offset has the unit of the annual series. It fits daily and monthly data if the annual
values are means (temperature), but not if they are totals.

## Monthly factors

Breaks often affect the seasons differently: a gauge that loses more snow than rain, or a radiation error of a
thermometer that is larger in summer. [`estimate_monthly`][rucola.HomogenizationResult.estimate_monthly] estimates
the seasonal cycle of each correction from monthly data. It returns a new result, which `apply_to` then uses:

```python
import math

# Monthly mean temperatures; before 1995 station A is too cold, in July by 1.6 °C, in January not at all
months = pl.date_range(date(1971, 1, 1), date(2020, 12, 1), "1mo", eager=True)
weather = [rng.gauss(0, 1.5) for _ in months]
monthly = pl.DataFrame(
    {
        "station_id": sid,
        "date": day,
        "value": 9
        - 9 * math.cos(2 * math.pi * (day.month - 1) / 12)
        + shared
        + rng.gauss(0, 0.4)
        - (sid == "A" and day.year < 1995) * (0.8 + 0.8 * math.cos(2 * math.pi * (day.month - 7) / 12)),
    }
    for sid in "ABCDEFGHIJ"
    for day, shared in zip(months, weather, strict=True)
)

annual = rucola.compute_annual_means(monthly)
result = rucola.Rucola.from_polars(annual).run(rucola.RunConfig(mode="difference")).normalize()
result = result.estimate_monthly(monthly)  # the uncorrected data of all stations

result.corrections  # with a column monthly_factors: January to December
corrected = result.apply_to(monthly)  # each value gets the factor of its month
daily_dates = pl.date_range(date(1994, 1, 1), date(1995, 12, 31), "1d", eager=True)
daily = pl.DataFrame({"station_id": "A", "date": daily_dates, "value": 10.0})
smooth = result.apply_to(daily)  # changes a little from day to day
```

`monthly_values` are the **uncorrected** monthly data behind the annual series, of **all** stations: the
reference stations are needed too. They are monthly totals or means, as
[`compute_monthly_totals`][rucola.preprocessing.compute_monthly_totals] and
[`compute_monthly_means`][rucola.preprocessing.compute_monthly_means] return them, and must make up the annual
series:

- Difference mode: the yearly means of the months are the annual values.
- Ratio mode: their yearly means or their yearly totals are the annual values. So monthly means fit annual means
  (for example of wind speed), and monthly totals fit annual totals, or annual means of monthly totals.

Data that fit neither raise an error, such as daily averages per month for an annual series of totals (off by a
factor of about 30), and so do data already corrected, if the yearly values show it. In ratio mode a
unit that is off by a factor between about 10 and 15 cannot be told apart from the difference between totals and
means, which is 12; so precipitation in tenths of a millimetre passes. The ratio factors are the same in any
unit.

### How it works

Breaks, annual factors and `annual_corrected` stay as they are. For each correction:

1. Every calendar month of the station is compared with the reference stations of the step that found the
   break, corrected with their annual factors. A single value that is far from the others of its period, such as
   an extreme month at this station only, is moved inwards (beyond 3.5 scaled median absolute deviations). In
   ratio mode a calendar month in which more than a third of the values are zero is left as it is.
2. A yearly cycle with two harmonics is fitted to the 12 monthly steps at the break, weighted by their noise.
3. The cycle is shrunk toward no cycle the noisier it is, the second harmonic more.
4. It is rescaled, so that the annual correction stays the same.

Monthly values get the factor of their month. For daily values the factor changes smoothly from day to day, so
that its mean over each calendar month is the monthly factor, also over year ends and leap years
(following Sheng and Zwiers, 1998). At a break it jumps, as the constant factor does. Ratio factors stay
positive: where this interpolation would overshoot in a month with a very small factor, its curve is flattened.

`apply_to` detects the resolution of each station from its dates and raises if they do not settle it; pass
`resolution="daily"`, `"monthly"` or `"annual"` then, and also for a series that holds one calendar month only.
Annual values get the annual factor.

### When to use it

Use it if you analyse seasons or months and can expect that the causes of breaks in your data act differently
through the year. In simulated networks of 5 or 11 stations with 60 years of data, the error (RMSE) of the
monthly values at stations with a break, compared with constant factors, changed as follows:

| Seasonal cycle of the break | Temperature | Precipitation, temperate | Precipitation, dry summers |
|---|---|---|---|
| none | +2 % | +2 % | +3 % |
| moderate | -32 % | -20 % | -17 % |
| strong | -62 % | -48 % | -48 % |
| irregular (not one sinusoid) | -41 to -51 % | -34 to -43 % | -33 to -37 % |

"Moderate" is a cycle with an amplitude of 0.2 to 0.4 °C, or a precipitation factor that differs by 8 to 16 %
between snowy and snow-free months; "strong" is 0.5 to 1 °C, or 22 to 49 %. With `RunConfig(final_check=True)`
or with three tests instead of SNHT alone, the gains were about the same.

Keep constant factors if the breaks in your data are unlikely to depend on the season: without a seasonal cycle, monthly factors add a little
noise. Stations corrected although they have no break get slightly worse too (+2 to +5 %). For precipitation,
the benchmark of the COST HOME action found annual corrections better than monthly ones with the method PRODIGE
([Venema et al., 2012](https://doi.org/10.5194/cp-8-89-2012)); unsmoothed monthly factors were also worse than
constant ones in the simulations here unless the cycle was strong.

**Expect less on real data.** The figures come from simulated data whose breaks are sudden shifts with a smooth
or simple seasonal cycle, detected in the same kind of network. Break years that are wrong by a year or two
reduce the gain, and so do weakly correlated stations: with twice the local noise, a moderate cycle gained only
about 4 % (precipitation) to 10 % (temperature). Changes in extremes or variance, gradual changes, other record
lengths and larger networks were not tested.

A period of only a few years between two breaks or at an end of the record makes the cycle uncertain. Limiting
single extreme values helps, but an extreme season at one station alone in a period of 6 or 7 years can still
make the monthly factors worse than the constant one.

### Agreement with the annual series

The factors agree with the annual correction of each period between two breaks:

- Difference mode: the 12 offsets average to the annual offset, so the annual means of complete years equal
  `annual_corrected`. Annual means of daily values differ very slightly from that, as months differ in length.
- Ratio mode: the mean values of each month in the period, corrected, add up to what the annual factor gives. Single
  years differ, because their months have other shares than the mean. A period whose correction stays constant
  while a later one gets monthly factors agrees only approximately (up to about 1 % off). In DWD data for Saxony, 99 % of the
  corrected annual precipitation totals were within 2 % of those with constant factors, the largest difference
  was 9 %.

### Where the factor stays constant

A correction keeps its constant factor, and one warning lists all of them, if there is no monthly data of the
station or of any of its reference stations, if the result does not record its reference stations, if manual
overrides put two corrections into one year or give a ratio of 0, or if there are too few values: at least 8
calendar months need values in at least 3 years both in the period before the break and in the period after the
station's **last** break, with which all earlier periods are compared. If the last period is too short (a break
near the end of the record), the earlier corrections are compared with the latest period that has enough years,
and the later ones stay constant. Reference stations without data, or not in the result, are left
out and named in the same warning. After `RunConfig(station_ids=[...])` the result does not hold the
corrections of the other stations, so pass a result of all stations.

Results with monthly factors are saved by `to_json` like any other. Earlier rucola versions cannot load them.
After `normalize()` estimate them again.

### Sources

- Sheng, J. and Zwiers, F. (1998): An improved scheme for time-dependent boundary conditions in atmospheric
  general circulation models. *Climate Dynamics* 14, 609-613.
  [doi:10.1007/s003820050244](https://doi.org/10.1007/s003820050244)
- Venema, V. K. C. et al. (2012): Benchmarking homogenization algorithms for monthly data. *Climate of the Past*
  8, 89-115. [doi:10.5194/cp-8-89-2012](https://doi.org/10.5194/cp-8-89-2012)
- [The study behind this method](https://github.com/earthobservations/rucola/issues/51)

## Limits

Neither constant nor monthly factors correct changes in the daily distribution: extremes, variance or the number
of wet days. The annual values of the corrected data can be homogeneous while their daily statistics are not.
