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
totals for ratio mode, means for difference mode. If you winsorized before aggregating, pass the winsorized
data for that equality, or the raw data to keep the extremes; they are then scaled like all other values.

## Precipitation and other non-negative values

Ratio factors are not negative, so no value turns negative and zeros stay zero. Difference offsets can produce
negative values and are not clipped, so use ratio mode for quantities that cannot be negative.

In difference mode the offset has the unit of the annual series. It fits daily and monthly data if the annual
values are means (temperature), but not if they are totals.

## Limits of constant factors

One factor or offset per break is applied to all seasons and all magnitudes. It does not correct

- a shift that differs between seasons, such as a gauge that loses more snow than rain, or a radiation error
  of a thermometer that is larger in summer;
- changes in the daily distribution: extremes, variance or the number of wet days.

The annual values of the corrected data can be homogeneous while its seasonal or daily statistics are not.
Monthly factors are not available yet.
