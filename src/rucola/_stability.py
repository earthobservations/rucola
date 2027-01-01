"""How often each break returns when the run is repeated on random subsets of the stations."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import replace
from numbers import Integral, Real
from typing import TYPE_CHECKING

import polars as pl

from rucola._progress import progress_bar

if TYPE_CHECKING:
    from rucola import Rucola, RunConfig

_SCHEMA = {
    "station_id": pl.String,
    "break_year": pl.Int32,
    "factor": pl.Float64,
    "share": pl.Float64,
    "n_subsets": pl.Int32,
}


def _returned(breaks: list[int], others: list[int], window: int) -> set[int]:
    """Return the years of `breaks` that have a partner in `others` at most `window` years away.

    A year of `others` is the partner of one break at most. As many breaks as
    possible get one, and among such pairings the one with the closest years
    counts. Both lists are sorted and without duplicates or with equal ones.
    """
    # best[j]: (pairs, -distance, indices of the paired breaks) using others[:j]
    best: list[tuple[int, int, tuple[int, ...]]] = [(0, 0, ())] * (len(others) + 1)
    for i, year in enumerate(breaks):
        row = [best[0]]
        for j, other in enumerate(others):
            found = max(row[j], best[j + 1], key=lambda b: b[:2])
            distance = abs(year - other)
            if distance <= window:
                pairs, total, paired = best[j]
                found = max(found, (pairs + 1, total - distance, (*paired, i)), key=lambda b: b[:2])
            row.append(found)
        best = row
    return {breaks[i] for i in best[-1][2]}


def _check_arguments(n_subsets: int, drop: float, window: int, seed: int) -> None:
    if not isinstance(n_subsets, Integral) or n_subsets < 1:
        msg = f"n_subsets must be an integer >= 1, got {n_subsets!r}."
        raise ValueError(msg)
    if not isinstance(drop, Real) or not 0 < drop < 1:
        msg = f"drop must be a number above 0 and below 1, got {drop!r}."
        raise ValueError(msg)
    if not isinstance(window, Integral) or window < 0:
        msg = f"window must be an integer >= 0, got {window!r}."
        raise ValueError(msg)
    if not isinstance(seed, Integral):
        msg = f"seed must be an integer, got {seed!r}."
        raise ValueError(msg)  # noqa: TRY004  # as for the other arguments


def stability(  # noqa: PLR0913
    data: Rucola,
    config: RunConfig,
    *,
    n_subsets: int,
    drop: float,
    window: int,
    seed: int,
) -> pl.DataFrame:
    """Implement :meth:`rucola.Rucola.stability`."""
    _check_arguments(n_subsets, drop, window, seed)
    data._check_station_ids(config.station_ids)  # noqa: SLF001
    # All stations, as the ones to leave out are drawn from those the run uses
    quiet = replace(config, station_ids=None, progress=False, on_step=None)
    bar = progress_bar(config.progress, stacklevel=4, total=n_subsets + 1, desc="stability", unit="run")

    full = data.run(quiet).station_detections
    if bar is not None:
        bar.update(1)
    used = sorted(sid for sid, d in full.items() if d.group != "INSUFFICIENT_DATA")
    wanted = set(used if config.station_ids is None else config.station_ids)
    breaks = {
        sid: sorted(full[sid].corrections, key=lambda c: c.break_year)
        for sid in used
        if sid in wanted and full[sid].corrections
    }
    if not breaks:
        if bar is not None:
            bar.close()
        return pl.DataFrame(schema=_SCHEMA)

    # At least one station, or small networks would be repeated unchanged, and never all of them
    n_drop = min(max(1, math.floor(drop * len(used) + 0.5)), len(used) - 1)
    rng = random.Random(int(seed))  # noqa: S311
    taken = dict.fromkeys(breaks, 0)
    returned = {sid: dict.fromkeys((c.break_year for c in found), 0) for sid, found in breaks.items()}
    for _ in range(n_subsets):
        dropped = rng.sample(used, n_drop)
        subset = copy.copy(data)  # shares the loaded and checked data
        subset.values = data.values.filter(~pl.col("station_id").is_in(dropped))
        subset.stations = data.stations.filter(~pl.col("station_id").is_in(dropped))
        detections = subset.run(quiet).station_detections
        for sid, found in breaks.items():
            if sid not in detections:  # left out
                continue
            taken[sid] += 1
            others = sorted(c.break_year for c in detections[sid].corrections)
            for year in _returned([c.break_year for c in found], others, window):
                returned[sid][year] += 1
        if bar is not None:
            bar.update(1)
    if bar is not None:
        bar.close()

    rows = [
        {
            "station_id": sid,
            "break_year": c.break_year,
            "factor": c.factor,
            "share": returned[sid][c.break_year] / taken[sid] if taken[sid] else None,
            "n_subsets": taken[sid],
        }
        for sid, found in breaks.items()
        for c in found
    ]
    return pl.DataFrame(rows, schema=_SCHEMA)
