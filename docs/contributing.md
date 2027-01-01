# Contributing

## Setup

```bash
git clone https://github.com/earthobservations/rucola
cd rucola
uv sync --all-groups --python 3.15+gil
```

`+gil` keeps uv from picking a free-threaded Python build, for which Polars ships no wheels.

## Development workflow

```bash
poe format            # auto-format with ruff
poe lint              # check formatting and linting
poe type              # type-check with ty
poe test              # fast unit tests (default)
poe test-slow         # full pipeline tests
poe test-all          # everything including DWD integration tests
poe check             # lint + type + audit + test
```

## Running specific test groups

```bash
poe test-unit         # pure function tests, no I/O
poe test-slow         # tests that run the full 6-step procedure
poe test-integration  # tests that call the DWD API (requires network)
```

CI runs the fast and slow tests before a release is published, and on pull requests that change
code, dependencies, the Tests workflow, or a file with tested code examples (`README.md`,
`docs/guide/quickstart.md`). They cover Python 3.12 to 3.15 with the versions in `uv.lock`,
and Python 3.12 with the oldest supported Polars, DuckDB and PyArrow releases.

The integration tests have their own workflow. It runs weekly, can be started manually, and runs on
pull requests that change `src/`, the integration tests or that workflow. This check is not required
for merging: a failure can come from your change, but also from DWD revising its data or from the
network.

## Benchmarks

```bash
uv run python -m benchmarks.procedure                            # the procedure on networks with known breaks
uv run --with-editable . benchmarks/critical_values.py           # false-positive rates of the tests
uv run --with-editable . benchmarks/run.py                       # run time for 50, 100 and 200 stations
```

`tests/test_benchmark.py` is a small version of the first one and runs with the slow tests. See
[the benchmark results](guide/algorithm.md#benchmark-on-simulated-networks).

## Security and hygiene

```bash
poe audit             # scan dependencies for vulnerabilities (uv audit)
poe deptry            # check for unused/missing dependencies
poe zizmor            # audit GitHub Actions workflows
```

## Project layout

```
src/rucola/
├── __init__.py          # Rucola, RunConfig — public API and 6-step procedure
├── _algorithms.py       # haversine, Q-series, neighbor selection, correction
├── _homogeneity.py      # SNHT, Buishand, Pettitt, Worsley, Easterling-Peterson, STARS
├── _normalization.py    # NormalizationConfig, Normalizer
├── _preprocessing.py    # input cleaning, winsorize_outliers, monthly/annual aggregation
├── _results.py          # DetectionResult, HomogenizationResult, serialization
└── preprocessing.py     # public preprocessing API
```

## Pull requests

- Target the `main` branch
- All CI checks must pass (lint, type, tests)
- Add tests for new behaviour — aim to keep coverage above 70 %
- Update `CHANGELOG.md` under `[Unreleased]`
