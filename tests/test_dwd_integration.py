"""Integration tests — full homogenization pipeline on DWD annual data for Saxony.

Locked expected values from a verified run on 2026-12-31. Update if DWD substantially
revises historical records or the procedure changes.

The values changed from the 2026-06-17 run for four reasons: the SNHT critical values
were corrected (the old ones were too high, so SNHT, the default test, missed breaks),
neighbors whose records start, end or have gaps create far fewer false breaks, the
steps now follow González-Rouco et al. (2001) in which series are corrected, and
outliers in the first or last years no longer hide most breaks.

Only the years up to _LAST_YEAR, and stations with values in them, are used: DWD adds a
year and new stations every January, and one more year is enough to move breaks. To use
later years, raise it and lock new values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
import pytest

import rucola

if TYPE_CHECKING:
    from rucola._algorithms import CorrectionMode

_SQL = "region = 'Sachsen'"
_MIN_BREAK_YEAR = 1800
_LAST_YEAR = 2025
_GROUP_TOLERANCE = 5
_CORRECTION_TOLERANCE = 10


@dataclass(frozen=True)
class _Scenario:
    """Configuration and expected results for one parameter's integration test."""

    wd_parameter: tuple[str, str, str]  # (resolution, dataset, parameter_name)
    mode: CorrectionMode
    n_stations: int
    expected_groups: dict[str, int]
    expected_corrections: int
    expected_final_check: int  # corrections left with final_check=True
    expected_coverage: int  # corrections with target_neighbors_per_year=5
    min_factor: float
    max_factor: float


_PRECIPITATION = _Scenario(
    wd_parameter=("annual", "more_precip", "precipitation_amount"),
    mode="ratio",
    n_stations=380,
    expected_groups={
        "H4": 172,  # homogeneous without corrections
        "HC4": 81,  # corrected at step 2, clean at step 4
        "HC5": 34,  # corrected at step 4, clean at step 5
        "HCC6": 10,  # corrected twice
        "ICC6": 2,  # still inhomogeneous after two corrections
        "IC4": 8,  # a further break at step 4, but step 6 did not find two
        "IC5": 4,  # the same at step 5
        "INSUFFICIENT_DATA": 69,
        "UNTESTABLE": 0,
    },
    expected_corrections=151,
    expected_final_check=82,
    expected_coverage=203,
    min_factor=0.5,  # multiplicative; < 0.5 or > 2.0 is physically implausible
    max_factor=2.0,
)

_TEMPERATURE = _Scenario(
    wd_parameter=("annual", "climate_summary", "temperature_air_mean_2m"),
    mode="difference",
    n_stations=58,
    expected_groups={
        "H4": 14,
        "HC4": 16,
        "HC5": 5,
        "HCC6": 5,  # corrected twice
        "ICC6": 2,  # still inhomogeneous after two corrections
        "IC4": 9,  # a further break at step 4, but step 6 did not find two
        "IC5": 0,  # the same at step 5
        "INSUFFICIENT_DATA": 7,
        "UNTESTABLE": 0,
    },
    expected_corrections=44,
    expected_final_check=18,
    expected_coverage=51,
    min_factor=-10.0,  # additive °C offset; ±10°C is the physical plausibility bound
    max_factor=10.0,
)


def _run_scenario(scenario: _Scenario) -> None:
    from wetterdienst.provider.dwd.observation import DwdObservationRequest  # noqa: PLC0415

    req = DwdObservationRequest(parameters=[scenario.wd_parameter])
    station_result = req.filter_by_sql(_SQL)

    stations = station_result.df.select("station_id", "latitude", "longitude")

    frames = [
        r.df.select(
            pl.col("station_id"),
            pl.col("timestamp").dt.replace_time_zone(None).cast(pl.Date).alias("date"),
            pl.col("value"),
            pl.col("parameter"),
        )
        for r in station_result.values().query()
    ]
    assert frames, "No value frames returned from wetterdienst"
    values = pl.concat(frames).filter(pl.col("date").dt.year() <= _LAST_YEAR).sort("station_id", "date")
    stations = stations.join(values, on="station_id", how="semi")  # new stations have later values only
    assert len(stations) == scenario.n_stations, f"Expected {scenario.n_stations} stations, got {len(stations)}"

    r = rucola.Rucola.from_polars(values, stations, parameter=scenario.wd_parameter[2])
    result = r.run(rucola.RunConfig(mode=scenario.mode))

    actual_groups: dict[str, int] = dict(result.summary.group_by("group").len().sort("group").rows())
    for group, expected in scenario.expected_groups.items():
        actual = actual_groups.get(group, 0)
        assert abs(actual - expected) <= _GROUP_TOLERANCE, f"Group {group!r}: expected ~{expected}, got {actual}"

    total_corrections = sum(len(d.corrections) for d in result.station_detections.values())
    assert abs(total_corrections - scenario.expected_corrections) <= _CORRECTION_TOLERANCE, (
        f"Expected ~{scenario.expected_corrections} corrections, got {total_corrections}"
    )

    checked = r.run(rucola.RunConfig(mode=scenario.mode, final_check=True))
    left = sum(len(d.corrections) for d in checked.station_detections.values())
    assert abs(left - scenario.expected_final_check) <= _CORRECTION_TOLERANCE, (
        f"Expected ~{scenario.expected_final_check} corrections after the final check, got {left}"
    )

    covered = r.run(rucola.RunConfig(mode=scenario.mode, target_neighbors_per_year=5))
    found = sum(len(d.corrections) for d in covered.station_detections.values())
    assert abs(found - scenario.expected_coverage) <= _CORRECTION_TOLERANCE, (
        f"Expected ~{scenario.expected_coverage} corrections with more neighbors for gaps, got {found}"
    )

    max_year: int = values.select(pl.col("date").dt.year().max()).item()
    for sid, det in result.station_detections.items():
        for corr in det.corrections:
            assert scenario.min_factor <= corr.factor <= scenario.max_factor, (
                f"Station {sid}: factor {corr.factor:.3f} outside [{scenario.min_factor}, {scenario.max_factor}]"
            )
            assert _MIN_BREAK_YEAR <= corr.break_year <= max_year, (
                f"Station {sid}: break year {corr.break_year} outside [{_MIN_BREAK_YEAR}, {max_year}]"
            )


@pytest.mark.integration
@pytest.mark.slow
def test_dwd_saxony_precipitation() -> None:
    """Full homogenization pipeline on 380 DWD annual precipitation stations in Saxony."""
    _run_scenario(_PRECIPITATION)


@pytest.mark.integration
@pytest.mark.slow
def test_dwd_saxony_temperature() -> None:
    """Full homogenization pipeline on 58 DWD annual mean temperature stations in Saxony."""
    _run_scenario(_TEMPERATURE)
