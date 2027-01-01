# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

**Detection and normalization results will differ from 0.1.0**, including break years, group classifications and corrections.

### Added

- `Rucola.from_duckdb` also accepts an open DuckDB connection, which it only reads and leaves open, e.g. for in-memory or attached databases and views over Parquet or CSV files.
- `InputSchema` maps your column names to rucola's, with `schema=` in `from_duckdb`, `from_csv` and `from_polars`.
- `from_duckdb(parameter_filter=...)` loads one parameter from a table that holds several.
- `HomogenizationResult.apply_to(values)` applies each station's corrections to daily, monthly or annual data, optionally at exact break dates from station metadata (`break_dates`). Results now record the correction `mode`; for results saved by 0.1.0, pass it to `apply_to`.
- Public `rucola.preprocessing` module; its functions are also importable from `rucola`.
- `compute_monthly_totals` and `compute_monthly_means`.
- `compute_annual_totals` / `compute_annual_means` accept monthly and annual input (`resolution`; by default integer years are annual, series of four or more records are judged by their spacing, and short series only by unambiguous dates, otherwise they are treated as daily with a warning) and a per-month completeness rule (`min_month_coverage`); `compute_annual_totals` can scale incomplete years (`rescale`, off by default). `parameter` is now optional.
- `winsorize_outliers(wet_threshold=...)`.
- `RunConfig(correlation_method="first_difference")` to select and weight reference stations by the correlation of year-to-year changes (default `"raw"`), `RunConfig.min_overlap_years` (default 10) and `RunConfig.min_neighbors` (default 1).
- Documentation: a daily-data-to-homogenized-series example.
- Documentation: how well the procedure finds and corrects breaks in simulated networks, including how often it corrects stations without a break (`benchmarks/procedure.py`).
- Python 3.15 support.
- Project links (documentation, repository, issues, changelog) and more keywords and classifiers in the package metadata, shown on PyPI from the next release.
- `p_value(test_result)`: a p-value comparable between tests (all built-in tests but STARS), `RunConfig(rank_by="p_value")` to take the break year from the test with the smallest one, and `RunConfig(break_window_years=...)` to make tests agree on the year during detection. Both options are off by default. Ranking by p-value is mostly less accurate at locating breaks (see the normalization guide).
- `to_dict` / `from_dict` for `RunConfig` and `NormalizationConfig`. Results now store the configurations and rucola versions that produced them, and `DetectionRecord.q_series` the Q-series of each applied break. Saved results from 0.1.0 still load.
- `RunConfig(final_check=True)` tests every correction again after the six steps, drops the unconfirmed ones (listed in `StationResult.dropped_by_final_check`) and estimates the others again. Off by default and not part of the paper: it corrects far fewer stations without a break, but also drops many corrections in real data (see the algorithm guide).
- `HomogenizationResult.estimate_monthly(monthly_values)` adds monthly factors to the corrections, which `apply_to` uses for monthly values and, changing smoothly from day to day, for daily ones (`resolution`). Not part of the paper, and nothing changes without the call.
- `RunConfig(target_neighbors_per_year=5)` adds reference stations, beyond `max_neighbors`, for the years in which fewer than 5 of them have data. Off by default and not part of the paper: with gappy records it finds more breaks, but in small networks it corrects more stations without one (see the algorithm guide).
- rucola has a logo: a rucola leaf with a step in its vein, like a series with a break.
- `Rucola.stability()` repeats the run on random subsets of the stations and reports the share in which each break returns, as single break years are often uncertain (see the algorithm guide).

### Changed

- `from_duckdb` loads only the columns that rucola uses, so `Rucola.values` and `Rucola.stations` no longer keep other columns of the tables. `stations_table` and `values_table` must name a table or view, not an expression such as `read_parquet(...)` or a quoted file path such as `'/path/stations.csv'`; create a view for those. A missing table or column raises a `ValueError`.
- **Breaking:** Polars 2 is now required (`>=2.0.0,<3.0.0`). Polars 1 is no longer supported.
- **Breaking:** The `duckdb` extra now requires DuckDB 2 (`>=2.0.0,<3.0.0`) and PyArrow 26 or newer; DuckDB 1.x is no longer supported by the extra. Database files written by DuckDB 1.x still load, but DuckDB 1.x cannot read files newly created by DuckDB 2 with its default storage version.
- The `tqdm` extra now requires tqdm 4.21.0 or newer; older releases fail with rucola's progress bar.
- `normalize()` corrections keep the step that detected them instead of `step=0`, which now marks manual overrides only. `HomogenizationResult.corrections` no longer rounds factors to four decimals.
- Loading a saved result with an unknown format number raises a `ValueError`.
- `NormalizationConfig.max_corrections_per_station` defaults to `None` (no cap) instead of 2, and applies to detected breaks only.
- The documentation is built with [Zensical](https://zensical.org/) instead of MkDocs and Material for MkDocs. `zensical.toml` replaces `mkdocs.yml`, versions are still deployed with `mike` (Zensical's fork), and `poe docs-build` now fails on warnings such as broken links.
- The `latest` documentation is the newest release; the documentation of the `main` branch is published as `dev`.
- The DWD integration tests have their own workflow. It runs weekly, on demand, and on pull requests that change `src/`, the integration tests or that workflow, but no longer on pushes. The check is not required for merging, since it can also fail when DWD revises its data or the network is unavailable.
- STARS: documented that `alpha` applies to each year, not to the whole series, so its false-positive rate grows with the series length. The calculation is unchanged.
- `run()` is faster, with the same results: about 1.3 times for 50 stations, 1.7 times for 100 and 2.3 times for 200 (3.8 s to 1.7 s on one 10-core machine; 70 years, `benchmarks/run.py`).

### Fixed

These can change results compared with 0.1.0:

- A station whose values never change is no longer used as a neighbor: rounding could give two such series a correlation of exactly 1 or -1, so that they were reported as homogeneous instead of `UNTESTABLE`. A pair now has no correlation if either series is constant, up to rounding, over the years both have.
- Outlying values in the first or last year or two of a series hide a break further inside it much less often: SNHT, Worsley and Easterling–Peterson recover it in simulations, Buishand's range test only partly. If a test's significant peak is within `min_years_from_end` of an end, with at most two values beyond it, `run()` repeats the test without them (`HomogenizationTest.detect_past_edges`); the `TestResult` then describes the shortened series. The step size is estimated without the left-out values, by `run()` and `normalize()`; with several tests, values that any significant test left out stay out, also if it puts the break in another year. With several tests, a 20-year series and outliers in the first two years, a weak break can still be corrected slightly worse than not at all. A real shift of one or two years at an end is looked past too, which raises the share of such series with a break reported elsewhere. Longer edge segments, such as a shift in the last four years, are not left out (see the algorithm guide).
- `normalize()` could return other corrections than `run()`: the cap of 2 kept the earliest of the breaks whose factors build on each other, and with several tests the median break year was paired with the factor of another year. The default configuration now reproduces `run()`, as long as the tests use the default `min_years_from_end` and `min_relative_signal`. `normalize()` applies only breaks that `run()` applied, and estimates later factors again when an earlier one is rejected. With a cap, the strongest breaks are kept instead of the earliest.
- Every manual override is applied; before, the cap dropped all but the first two without notice. An override for an unknown station ID warns.
- The six steps now follow González-Rouco et al. (2001) in what is corrected: the step 1 corrections serve only as references, step 2 tests the original series, step 5 adds no correction, and step 6 starts again from the original series. No series has more than two corrections, and `H4` means uncorrected. `HCC6` and `ICC6` always carry two corrections; if step 6 does not arrive at two, the station keeps the correction of step 2 or 4 and ends as `IC4` or `IC5`. The further break of an `IC4` station is recorded under `detections_by_step[4]`.
- `normalize()` no longer copies the group label when it applies other corrections than `run()`: the station is then `I4`, `IC4`, `IC5`, `ICC6`, or `UNVERIFIED` (new) for overrides and for breaks moved to another year.
- The second pass of step 6 (6b) chose and weighted reference stations with correlations from before the first pass had corrected the station.
- SNHT, the default test, used critical values that were too high, so real breaks were missed. It now uses the simulated values of Khaliq & Ouarda (2007), rescaled to rucola's standardisation (divisor `n`).
- Worsley and Easterling–Peterson flagged homogeneous short series too often and long ones too rarely. Their critical values now account for the correlation between neighbouring split points and are close to the nominal `alpha` (any `alpha > 0` is still accepted). The reported `critical_value` changes.
- `PettittTest` computed an incorrect U statistic, which often misplaced the break (usually too late) and could both miss real breaks and report spurious ones. Results of runs that use this test will change (#35).
- `winsorize_outliers` no longer erases precipitation at dry stations: for stations without negative values, zeros are by default excluded from the quartiles, which departs from Eq. 1 of González-Rouco et al. (2001) (`wet_threshold=float("-inf")` reproduces the paper's sample); also unlike the bare equation, a station with an IQR of 0 is left untrimmed with a warning, and thresholds are per station and `parameter`.
- NaN is treated as missing by `Rucola` and the preprocessing functions; before, it made a station `UNTESTABLE` or an annual value NaN.
- Annual coverage uses the real year length, so a leap year needs more days than before at the same `min_coverage`. A year without any valid value is null even with `min_coverage=0`.
- Integer `date` columns are read as years instead of days since 1970.
- Unsorted values are sorted by station and date on load instead of raising.
- A neighbor's mean level no longer shifts the reference when its record starts, ends or has gaps. Neighbors are expressed relative to their own level, in difference mode too, and where they cover different years the levels are made comparable. This changes results whenever the reference stations of a candidate do not all cover the same years; in ratio mode also, because a mean over a station's own years carried a smaller bias of the same kind. With identical coverage this step gives the same results up to rounding. False breaks remain likely where groups of neighbors share only a few years, because their levels are then poorly determined: in one simulated setup about half of such cases with 1 shared year and a quarter to a third with 3. Without a trend in the data this can be worse than before, in ratio mode and in difference mode for neighbors with similar mean levels (see the algorithm guide).
- A station that cannot be tested at a step (too few neighbors, or a series too short to show a break) is no longer treated as homogeneous or used as a homogeneous reference. It is labelled `UNTESTABLE` unless a later step tests it, so fewer stations may be `H4`/`HC4`/`HC5`, and other stations' references can change. Previously `UNTESTABLE` meant no neighbors at any step. Every station is now tested at step 4, including those without neighbors at step 2.
- `RunConfig.station_ids` limits only which stations are reported; the others remain available as references. Unknown IDs now raise a `ValueError`.
- `n_neighbors` in `HomogenizationResult.summary` counts the neighbors of the step behind the last applied correction (for step 6, its second pass), or of the last step that tested the station if there is none. Before, it always used the last step.
- `HomogenizationResult`'s representation counts "not homogeneous" instead of "corrected/remaining" stations.

Input that is now rejected with a clear error: infinite values; missing dates; float date columns; integer dates outside 1500–2200; in the aggregation functions, sub-daily data or two records on one day and `min_coverage` outside [0, 1]; in the annual aggregation functions, unsupported spacings such as weekly (the monthly functions aggregate them as daily data and warn if every month of a station is null); `run()` on empty values.

Also:

- The `from_*` constructors report missing columns (e.g. `station_id`) instead of failing with a Polars error.
- Text `date` columns are still read as ISO dates, although Polars 2 no longer casts strings to dates. `Categorical` and `Enum` date columns, such as DuckDB `ENUM`, failed before.
- The `duckdb` extra now installs `pyarrow`, so `Rucola.from_duckdb` works after `pip install rucola[duckdb]`. If `pyarrow` is missing, the `ImportError` says how to install it.
- Failing tests now fail the Tests workflow, which also runs the slow tests on every matrix entry.
- A release is published to PyPI only after the tests pass.
- Documentation: the algorithm guide gave the correction formulas inverted. Earlier values are multiplied by the ratio factor, or have the difference offset added. The guide also now divides the candidate by its own mean in the ratio Q-series and counts six tests.
- Documentation: `StepIn` step numbers (step 6 is `61`/`62`; 1, 3, 5 and 6 match nothing), the inclusive `NSignificantAbove` / `NeighborCountAbove` thresholds, the optional `parameter` column, `RunConfig.progress` / `on_step`, the project layout and the changelog links.
- Documentation: what `Rucola.run()` does before step 1 (it neither winsorizes nor aggregates), which stations serve as references at each step, and the documentation site description.
- Documentation: the `MagnitudeAbove` / `SignalAbove` thresholds are strict.

## [0.1.0] - 2026-06-17

### Added

- Six-step SNHT homogenization pipeline (`Rucola.run()` / `.normalize()`) implementing González-Rouco et al. (2001), including the **step 6c diagnostic re-test** of the doubly-corrected series. `HCC6` is assigned only when consensus confirms the series is homogeneous after the two González-Rouco corrections; otherwise the station is classified `ICC6`. The re-test result is stored under `detections_by_step[63]` for inspection and never applied as a correction.
- Six statistical breakpoint tests: SNHT (Alexandersson 1986), Buishand range (Buishand 1982), Pettitt (Pettitt 1979), Worsley likelihood ratio (Worsley 1979), Easterling–Peterson two-phase regression (Easterling & Peterson 1995), and STARS sequential regime-shift (Rodionov 2004). STARS is configurable via `l` (minimum regime length / RSI confirmation window).
- `ratio` and `difference` correction modes for precipitation and temperature respectively.
- Constructors: `Rucola.from_polars`, `Rucola.from_csv`, `Rucola.from_duckdb`. `Rucola.__init__` validates inputs for duplicate dates and multiple parameters with fail-fast `ValueError`s.
- `NormalizationConfig` with `consensus`, `tiebreak`, `break_window_years`, `min_correction_magnitude`, `min_relative_signal`, `min_years_from_end`, `max_corrections_per_station`, `predicate`, and `overrides` controls. `min_relative_signal` rejects test results below a configurable ratio of test statistic to critical value, even when significant; mirrored on `HomogenizationTest`.
- Composable break predicates: `YearBetween`, `StationIn`, `StepIn`, `MagnitudeAbove`, `TestSignificant`, `SignalAbove`, `NSignificantAbove`, `NeighborCountAbove`, combinable with `&` / `|` / `~` and fully serializable via `to_dict` / `BreakPredicate.from_dict`.
- `DetectionResult` and `HomogenizationResult` result types with `to_json` / `from_json` round-trip serialization. `DetectionRecord.break_year` is typed `int | None` and is `None` when no test qualified at that step.
- Winsorization and annual aggregation helpers (`winsorize_outliers`, `compute_annual_totals`, `compute_annual_means`).
- DWD integration tests for Saxony precipitation (380 stations) and temperature (58 stations) with locked expected values.
- pytest marker scheme: `unit`, `slow`, `integration`.
- `poe` tasks: `test`, `test-unit`, `test-slow`, `test-integration`, `test-all`, `check`, `lint`, `format`, `type`, `docs-serve`, `docs-build`, `audit`, `deptry`, `zizmor`, `coverage`.
- Interactive `notebooks/saxony_station_homogenization.py` (marimo) with colour-coded group stat cards, group-breakdown stacked-bar chart, colour-coded category column on the detection summary table, colour emoji prefixes on station-picker labels, and a "Only stations with corrections" toggle for the Step 4 chart picker.

[Unreleased]: https://github.com/earthobservations/rucola/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/earthobservations/rucola/releases/tag/v0.1.0
