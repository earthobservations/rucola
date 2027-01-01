# /// script
# requires-python = ">=3.12"
# dependencies = ["polars>=2,<3"]
# ///
"""Time run() on synthetic networks of correlated stations.

Each network covers 70 years.  Every second station has one break in the mean,
and 2 % of the values are missing.  Prints the fastest of a few runs per number
of stations.  Run with::

    uv run --with-editable . benchmarks/run.py

Other sizes can be given as arguments.  Seeded, takes about 10 seconds.
"""

from __future__ import annotations

import random
import sys
import time

import polars as pl

from rucola import Rucola

SEED = 20261231
SIZES = (50, 100, 200)
YEARS = range(1950, 2020)
MISSING = 0.02
REPEATS = 3


def network(n_stations: int) -> Rucola:
    """Build a network whose stations share a regional signal."""
    rng = random.Random(SEED)  # noqa: S311
    regional = [rng.gauss(0, 1) for _ in YEARS]
    values: list[tuple[str, int, float]] = []
    stations: list[tuple[str, float, float]] = []
    for i in range(n_stations):
        station_id = f"S{i:04d}"
        level = rng.uniform(400, 900)
        break_year = rng.randrange(YEARS[10], YEARS[-10]) if i % 2 == 0 else None
        factor = rng.choice([0.8, 0.85, 1.15, 1.25])
        for year, signal in zip(YEARS, regional, strict=True):
            if rng.random() < MISSING:
                continue
            value = level * (1 + 0.1 * signal + rng.gauss(0, 0.05))
            if break_year is not None and year < break_year:
                value *= factor
            values.append((station_id, year, value))
        stations.append((station_id, 50 + rng.random(), 10 + rng.random()))
    return Rucola.from_polars(
        pl.DataFrame(values, schema=["station_id", "date", "value"], orient="row"),
        pl.DataFrame(stations, schema=["station_id", "latitude", "longitude"], orient="row"),
    )


def main() -> None:
    """Time run() and print one line per network size."""
    sizes = [int(a) for a in sys.argv[1:]] or SIZES
    print(f"{'stations':>8}{'seconds':>10}")
    for n_stations in sizes:
        rucola = network(n_stations)
        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            rucola.run()
            times.append(time.perf_counter() - start)
        print(f"{n_stations:>8}{min(times):>10.2f}")


if __name__ == "__main__":
    main()
