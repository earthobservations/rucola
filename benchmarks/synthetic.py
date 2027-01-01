"""Seeded station networks with a shared climate signal and known breaks.

Every station is a mixture of a regional signal that all stations share, a local
part that is correlated between nearby stations and noise of its own, so that
neighbors correlate about as well as annual values of stations within some
100 km do.  Breaks are put into the *earlier* part of a series: the segment after
the last break is left as it was generated.  The true homogeneous series is
therefore the one measured in the conditions at the end of the record, which is
what a correction (of the values before a break) aims at.

``difference`` mode is temperature-like (°C, additive noise and breaks),
``ratio`` mode precipitation-like (mm per year, strictly positive, lognormal,
multiplicative breaks).  Only the standard library and Polars are used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date
from typing import Literal

import polars as pl

Mode = Literal["ratio", "difference"]
Series = dict[int, float]

_LATITUDE, _LONGITUDE = 50.0, 10.0
_KM_PER_DEGREE = 111.0


@dataclass(frozen=True)
class Climate:
    """Standard deviations of one mode; in ratio mode those of the logarithm."""

    level: tuple[float, float]  # range of the station means (°C or mm)
    regional: float  # shared by all stations
    local: float  # correlated between nearby stations
    noise: float  # of one station alone
    trend: float  # per year, if the network has a trend
    shift: tuple[float, float]  # range of the size of a break (°C or log ratio)


CLIMATES: dict[Mode, Climate] = {
    "difference": Climate((7.0, 10.0), regional=0.6, local=0.25, noise=0.15, trend=0.02, shift=(0.3, 1.0)),
    "ratio": Climate((500.0, 1100.0), regional=0.15, local=0.07, noise=0.04, trend=0.002, shift=(0.08, 0.25)),
}


@dataclass(frozen=True)
class NetworkConfig:
    """Shape of a simulated network.

    Parameters
    ----------
    n_stations, n_years :
        Size of the network and length of a full record.
    trend :
        Add the trend of the climate to all stations.
    gaps :
        Give some stations a later start, an earlier end and missing years.
    share_broken, share_two :
        Probability that a station has breaks at all, and that such a station has two.
    shift :
        Range of the break sizes; ``None`` takes that of the climate.
    edge :
        Fewest years of a record before the first and from the last break on.
    spacing :
        Fewest years between two breaks of a station.
    extent_km :
        Side length of the square the stations lie in.
    decay_km :
        Distance at which the correlation of the local part has fallen to 1/e.

    """

    n_stations: int = 10
    n_years: int = 60
    trend: bool = False
    gaps: bool = False
    share_broken: float = 0.5
    share_two: float = 0.3
    shift: tuple[float, float] | None = None
    edge: int = 7
    spacing: int = 10
    extent_km: float = 150.0
    decay_km: float = 200.0


@dataclass(frozen=True)
class Break:
    """A known inhomogeneity.

    ``year`` is the first year of the later segment.  ``size`` is the correction
    a perfect homogenization applies to all values before it: an offset in
    difference mode, a factor in ratio mode.
    """

    year: int
    size: float


@dataclass(frozen=True)
class Network:
    """A simulated network with its truth."""

    mode: Mode
    positions: dict[str, tuple[float, float]]  # latitude, longitude
    truth: dict[str, Series]  # homogeneous values, in the years with an observation
    observed: dict[str, Series]
    breaks: dict[str, list[Break]]  # empty for homogeneous stations, else by year

    def values(self) -> pl.DataFrame:
        """Observed values as the ``values`` table of :class:`~rucola.Rucola`."""
        rows = [(s, date(year, 1, 1), v) for s, series in self.observed.items() for year, v in series.items()]
        return pl.DataFrame(rows, schema=["station_id", "date", "value"], orient="row")

    def stations(self) -> pl.DataFrame:
        """Return the ``stations`` table of :class:`~rucola.Rucola`."""
        rows = [(s, lat, lon) for s, (lat, lon) in self.positions.items()]
        return pl.DataFrame(rows, schema=["station_id", "latitude", "longitude"], orient="row")


def _cholesky(matrix: list[list[float]]) -> list[list[float]]:
    """Lower triangular L with L Lᵀ = matrix (symmetric, positive definite)."""
    lower = [[0.0] * len(matrix) for _ in matrix]
    for i, row in enumerate(matrix):
        for j in range(i + 1):
            rest = row[j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(rest) if i == j else rest / lower[j][j]
    return lower


def _record(rng: random.Random, years: list[int], config: NetworkConfig) -> list[int]:
    """Years in which a station has a value."""
    if not config.gaps:
        return years
    start = rng.randint(1, len(years) // 3) if rng.random() < 0.4 else 0  # noqa: PLR2004
    end = len(years) - (rng.randint(1, len(years) // 6) if rng.random() < 0.2 else 0)  # noqa: PLR2004
    present = [y for y in years[start:end] if rng.random() > 0.02]  # noqa: PLR2004
    if rng.random() < 0.3:  # noqa: PLR2004
        length = rng.randint(2, 5)
        first = rng.randrange(len(present) - length)
        del present[first : first + length]
    return present


def _break_years(rng: random.Random, record: list[int], config: NetworkConfig) -> list[int]:
    """Draw up to two break years with enough of the record around them."""
    if rng.random() >= config.share_broken:
        return []
    two = rng.random() < config.share_two
    inner = record[config.edge : len(record) - config.edge + 1]
    if not inner:
        return []
    first = rng.choice(inner)
    others = [y for y in inner if abs(y - first) >= config.spacing]
    return sorted([first, rng.choice(others)]) if two and others else [first]


def make_network(seed: int | str, mode: Mode, config: NetworkConfig | None = None) -> Network:
    """Draw a network; the same arguments give the same network."""
    config = config or NetworkConfig()
    rng = random.Random(f"{seed}/{mode}")  # noqa: S311  # seeded simulation
    climate = CLIMATES[mode]
    ids = [f"S{i:02d}" for i in range(config.n_stations)]
    years = list(range(2021 - config.n_years, 2021))
    km = {s: (rng.uniform(0, config.extent_km), rng.uniform(0, config.extent_km)) for s in ids}
    east = _KM_PER_DEGREE * math.cos(math.radians(_LATITUDE))
    positions = {s: (_LATITUDE + y / _KM_PER_DEGREE, _LONGITUDE + x / east) for s, (x, y) in km.items()}

    lower = _cholesky(
        [[math.exp(-math.dist(km[a], km[b]) / config.decay_km) + (1e-9 if a == b else 0.0) for b in ids] for a in ids]
    )
    anomalies: dict[str, Series] = {s: {} for s in ids}
    for i, year in enumerate(years):
        shared = rng.gauss(0, climate.regional) + (climate.trend * i if config.trend else 0.0)
        independent = [rng.gauss(0, 1) for _ in ids]
        for s, row in zip(ids, lower, strict=True):
            local = climate.local * sum(a * b for a, b in zip(row, independent, strict=False))
            anomalies[s][year] = shared + local + rng.gauss(0, climate.noise)

    truth: dict[str, Series] = {}
    observed: dict[str, Series] = {}
    breaks: dict[str, list[Break]] = {}
    low, high = config.shift or climate.shift
    for s in ids:
        level = rng.uniform(*climate.level)
        record = _record(rng, years, config)
        if mode == "ratio":
            truth[s] = {y: level * math.exp(anomalies[s][y]) for y in record}
        else:
            truth[s] = {y: level + anomalies[s][y] for y in record}
        breaks[s] = []
        for year in _break_years(rng, record, config):
            size = rng.choice((-1, 1)) * rng.uniform(low, high)
            breaks[s].append(Break(year, math.exp(size) if mode == "ratio" else size))
        observed[s] = {}
        for y, value in truth[s].items():
            before = [b.size for b in breaks[s] if y < b.year]
            observed[s][y] = value / math.prod(before) if mode == "ratio" else value - sum(before)
    return Network(mode, positions, truth, observed, breaks)
