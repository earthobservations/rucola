# Getting Started

## Input data

rucola expects two DataFrames (or CSV files / DuckDB tables):

| Table | Required columns |
|---|---|
| `stations` | `station_id`, `latitude`, `longitude` |
| `values` | `station_id`, `date`, `value` |

`date` is a date, datetime or integer year. Rows may be in any order. Missing values are null or NaN; infinite values are rejected.

Values must be pre-aggregated to **annual resolution** and pre-filtered to a **single parameter** before passing to `Rucola`.

A `parameter` column in `values` is optional. If present, loading fails when it holds more than one distinct value.

## From daily data to a homogenized series

The functions in `rucola.preprocessing` (also importable from `rucola`) turn daily data into the annual series `Rucola` needs. This example builds synthetic daily precipitation in which station A records 25 % too little before 2006; replace it with your own data.

```python
import random
from datetime import date

import polars as pl
import rucola
from rucola.preprocessing import compute_annual_totals, compute_monthly_totals, winsorize_outliers

rng = random.Random(0)
days = pl.date_range(date(1991, 1, 1), date(2020, 12, 31), "1d", eager=True)
regional = [rng.expovariate(0.2) if rng.random() < 0.45 else 0.0 for _ in days]
daily = pl.concat(
    pl.DataFrame({"station_id": sid, "date": days, "value": [v * rng.uniform(0.2, 1.8) for v in regional]})
    for sid in "ABCDEF"
)
# The inhomogeneity to find
too_low = (pl.col("station_id") == "A") & (pl.col("date") < date(2006, 1, 1))
daily = daily.with_columns(pl.when(too_low).then(pl.col("value") * 0.75).otherwise("value").alias("value"))

# 1. Monthly totals, the resolution González-Rouco et al. (2001) trim outliers at
monthly = compute_monthly_totals(daily, min_coverage=0.9, rescale=True)

# 2. Replace extreme months by q75 + 3 IQR
monthly = winsorize_outliers(monthly)

# 3. Annual totals; a year needs all 12 months here
annual = compute_annual_totals(monthly, min_coverage=1.0, resolution="monthly")

# 4. Detect and correct breaks
homogenized = rucola.Rucola.from_polars(annual).run().normalize()
print(homogenized.summary)
print(homogenized.corrections)  # only A, 2006: earlier values times about 1.33
```

For temperature, use `compute_monthly_means` and `compute_annual_means`, and `RunConfig(mode="difference")`.

Things to decide for your data:

- **Incomplete years.** `min_coverage` (default 0.8) is the fraction of the actual year or month that must be present. A plain total of an incomplete period is biased low, which can look like a break; `rescale=True` scales it up to the full period. It is off by default because it assumes the missing part resembles the rest.
- **Seasonal gaps.** `compute_annual_totals(daily, min_month_coverage=0.8)` also requires every calendar month to be sufficiently complete.
- **Outliers.** `winsorize_outliers` trims high values only. For stations without negative values, zeros are left out of the quartiles so that dry periods do not lower the threshold (`wet_threshold`). A station whose quartiles coincide is not trimmed, with a warning.

## Loading data

### From Polars DataFrames

```python
import polars as pl
import rucola

values = pl.read_parquet("values.parquet").filter(
    pl.col("parameter") == "precipitation_height"
)
stations = pl.read_parquet("stations.parquet")

r = rucola.Rucola.from_polars(values, stations)
```

### From CSV files

```python
r = rucola.Rucola.from_csv("values.csv", "stations.csv")
```

### From a DuckDB file

Requires `pip install rucola[duckdb]`.

```python
r = rucola.Rucola.from_duckdb("climate.duckdb")
```

## Running the procedure

```python
from rucola import RunConfig

# Precipitation — multiplicative ratio correction
detection = r.run(RunConfig(mode="ratio"))

# Temperature — additive difference correction
detection = r.run(RunConfig(mode="difference"))
```

`run()` returns a `DetectionResult` containing raw breakpoint data for every station across all six steps.

## Choosing reference stations

```python
detection = r.run(
    RunConfig(
        station_ids=["S1"],  # report only these; all stations still serve as references
        correlation_method="first_difference",  # default "raw"
        min_overlap_years=15,  # default 10
        min_neighbors=3,  # default 1
    )
)
```

A station that cannot be tested, for example for lack of neighbors, is labelled `UNTESTABLE`; see the [algorithm guide](algorithm.md#stations-that-cannot-be-tested).

## Progress reporting

Set `progress=True` for a progress bar (requires `pip install rucola[tqdm]`; without it, a warning is issued and the run continues). For your own reporting, pass `on_step`, a callable receiving a step number and a description:

```python
detection = r.run(RunConfig(progress=True))

detection = r.run(RunConfig(on_step=lambda step, desc: print(step, desc)))
```

`on_step` is called each time a step finishes and names what comes next: it receives the numbers 2 to 6 as those steps are about to start, and then 7 with the description `"done"`. It is never called with 1.

## Applying corrections

```python
result = detection.normalize()

# Summary table: one row per station
print(result.summary)

# All applied corrections
print(result.corrections)

# Corrected annual series for one station
sid = next(iter(result.station_results))
print(result.station_results[sid].annual_corrected)
```

## Customising tests

By default only the SNHT is used. Pass multiple tests for consensus detection:

```python
detection = r.run(
    RunConfig(
        tests=[
            rucola.SNHTTest(),
            rucola.BuishandTest(),
            rucola.PettittTest(),
        ],
        mode="ratio",
    )
)
```

## Normalisation options

```python
from rucola import NormalizationConfig

result = detection.normalize(
    NormalizationConfig(
        consensus="majority",       # require >50 % of tests to agree ...
        tiebreak="skip",            # ... "strongest_signal" (default) accepts any one test
        break_window_years=3,
        min_correction_magnitude=0.02,
    )
)
```

## Break predicates

Predicates let you filter which detected breaks are actually applied during normalization. Combine them with `&` (AND), `|` (OR), and `~` (NOT):

```python
from rucola import (
    NormalizationConfig,
    YearBetween, StationIn,
    MagnitudeAbove, SignalAbove,
    NSignificantAbove, NeighborCountAbove,
)

# Only apply corrections within a historical window
result = detection.normalize(
    NormalizationConfig(predicate=YearBetween(min=1960, max=2010))
)

# Require strong statistical evidence and a minimum correction size
result = detection.normalize(
    NormalizationConfig(
        predicate=SignalAbove(1.5) & MagnitudeAbove(threshold=0.05)
    )
)

# At least 3 tests agree and at least 4 reference stations were used
result = detection.normalize(
    NormalizationConfig(
        predicate=NSignificantAbove(3) & NeighborCountAbove(4)
    )
)

# Restrict to a known-problematic subset of stations
result = detection.normalize(
    NormalizationConfig(predicate=StationIn({"S1", "S3"}))
)
```

See the [normalization guide](normalization.md) for a full explanation of all predicates and how they interact with consensus, tiebreak, and overrides.

## Saving and loading results

```python
# Save
detection.to_json("detection.json")
result.to_json("result.json")

# Load
detection = rucola.DetectionResult.from_json("detection.json")
result = rucola.HomogenizationResult.from_json("result.json")
```

## Markdown report

```python
print(detection.to_markdown())
```
