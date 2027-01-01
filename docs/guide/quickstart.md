# Getting Started

## Input data

rucola needs a table of values and, optionally, a table of stations, as Polars DataFrames, CSV files or DuckDB tables:

| Table | Column | Required | Type |
|---|---|---|---|
| `values` | `station_id` | yes | text or integer, compared as text |
| `values` | `date` | yes | date, datetime, ISO date as text (`2001-12-31`) or integer year |
| `values` | `value` | yes | number; missing values are null or NaN, infinite values are rejected |
| `values` | `parameter` | no | text; loading fails when it holds more than one distinct value |
| `stations` | `station_id` | yes | as in `values`; unique, and listing every station of `values` |
| `stations` | `latitude` | yes | number of degrees from -90 to 90 |
| `stations` | `longitude` | yes | number of degrees from -180 to 180 |

The stations table as a whole is optional; without it, no distance filter is available. Other columns are ignored, and rows may be in any order.

Values must be at **annual resolution** and hold a **single parameter** when `Rucola` gets them.

### Other column names

If your columns are named differently, describe them with an `InputSchema`. Give only the names that differ; it works the same way in `from_polars`, `from_csv` and `from_duckdb`.

```python
import polars as pl
import rucola

observations = pl.DataFrame({"id": ["A", "A"], "year": [2000, 2001], "rr": [812.0, 790.5]})
sites = pl.DataFrame({"id": ["A"], "lat": [51.0], "lon": [13.7]})

schema = rucola.InputSchema(station_id="id", date="year", value="rr", latitude="lat", longitude="lon")
renamed = rucola.Rucola.from_polars(observations, sites, schema=schema)
print(renamed.values.columns)  # ['station_id', 'date', 'value']
```

`from_polars` and `from_csv` match column names exactly. `from_duckdb` ignores case, as DuckDB does, except that without `parameter_filter` the parameter column under its default name is only read if it is spelled `parameter`.

`station_id` has one name for both tables. If yours differ, rename one of them first, for example with a view.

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

# 5. Correct the daily data
homogenized_daily = homogenized.apply_to(daily)
```

See [correcting daily and monthly data](corrections.md) for exact break dates and the limits of constant factors.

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

### From DuckDB

Requires `pip install rucola[duckdb]`. Pass the path of a database file, which is opened read-only:

```python
r = rucola.Rucola.from_duckdb("climate.duckdb")
```

Or pass an open connection, for example to read an in-memory or attached database, or a view over Parquet or CSV files. rucola only reads from it and leaves it open:

```python
import duckdb
import rucola

con = duckdb.connect()
con.execute("CREATE VIEW obs AS SELECT * FROM 'observations/*.parquet'")
con.execute("CREATE VIEW sites AS SELECT * FROM 'sites.csv'")

r = rucola.Rucola.from_duckdb(
    con,
    values_table="obs",
    stations_table="sites",
    schema=rucola.InputSchema(station_id="id", value="rr"),
    parameter_filter="precipitation_height",
)
```

`parameter_filter` loads only the rows whose parameter column holds that value, and also labels the result unless you pass `parameter`. The `parameter` argument alone is just a label. To select stations, use `RunConfig(station_ids=...)`, which keeps the other stations as references.

Table names are written as in SQL (`table`, `schema.table` or `database.schema.table`); double-quote a part that contains a dot. To read a DataFrame from a connection, register it with `con.register("obs", df)`: rucola does not pick up Python variables by their name.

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
