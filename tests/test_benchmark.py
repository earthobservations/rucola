"""The full procedure on simulated networks with known breaks.

A small version of ``benchmarks/procedure.py``.  The tolerances were chosen from
the spread of each measure over 80 independent sets of networks, of the size used
here: they should hold for practically any seed, not only for the ones used.  The
margin is smallest for the critical values, about 2.5 standard deviations.
"""

from __future__ import annotations

import pytest

import rucola
from benchmarks.scoring import WINDOW, Score, match, pooled
from benchmarks.synthetic import Mode, NetworkConfig, make_network

_MODES: tuple[Mode, ...] = ("difference", "ratio")
_SEED = "test"
_REALISTIC = NetworkConfig(trend=True, gaps=True)
_NETWORKS = 20
# Short series with one small break, where the power of a test shows
_SMALL_SHIFTS: dict[Mode, tuple[float, float]] = {"difference": (0.2, 0.3), "ratio": (0.06, 0.09)}
_SMALL_NETWORKS = 60


@pytest.mark.unit
@pytest.mark.parametrize("mode", _MODES)
def test_truth_is_the_observed_series_with_the_true_corrections(mode: Mode) -> None:
    """Applying each break's size to the values before its year gives the truth back."""
    network = make_network(1, mode, _REALISTIC)

    assert any(len(b) == 2 for b in network.breaks.values())  # noqa: PLR2004
    for sid, series in network.observed.items():
        for year, value in series.items():
            corrected = value
            for b in network.breaks[sid]:
                if year < b.year:
                    corrected = corrected * b.size if mode == "ratio" else corrected + b.size
            assert corrected == pytest.approx(network.truth[sid][year])
        if mode == "ratio":
            assert min(series.values()) > 0


@pytest.mark.unit
def test_match_uses_every_break_once() -> None:
    """The closest correction is the hit; a second one near the same break is not."""
    assert match([1980, 1981, 2000], [1981, 1995]) == [(1981, 1981)]
    assert match([1979, 1995 + WINDOW], [1981, 1995]) == [(1979, 1981), (1995 + WINDOW, 1995)]


@pytest.mark.slow
@pytest.mark.parametrize("mode", _MODES)
def test_breaks_are_found_and_corrected(mode: Mode) -> None:
    """SNHT finds most breaks, in about the right year, and corrects towards the truth."""
    s = pooled(f"{_SEED}/main", mode, _REALISTIC, rucola.SNHTTest(), _NETWORKS)

    assert s.hit_rate > 0.75  # noqa: PLR2004
    assert s.year_error < 2.5  # noqa: PLR2004
    # A correction of the wrong sign roughly doubles the error instead
    assert s.rmse < 0.4 * s.rmse_raw
    assert s.centred_rmse < 0.45 * s.centred_rmse_raw
    assert s.worse_share < 0.1  # noqa: PLR2004
    # Far above alpha = 0.05: breaks of the neighbors leak into the reference series
    assert s.false_alarm_rate < 0.5  # noqa: PLR2004


@pytest.mark.slow
def test_final_check_corrects_fewer_break_free_stations() -> None:
    """RunConfig(final_check=True) spares many of them and hardly loses a true break."""
    off, on = (
        sum(
            (pooled(f"{_SEED}/main", m, _REALISTIC, rucola.SNHTTest(), _NETWORKS, final_check=check) for m in _MODES),
            Score(),
        )
        for check in (False, True)
    )

    # Over 80 other sets of networks the ratio was 0.41 +- 0.11 and the loss 0.6 +- 0.4 points
    assert on.false_alarm_rate < 0.75 * off.false_alarm_rate
    assert on.hit_rate > off.hit_rate - 0.025


@pytest.mark.slow
def test_pettitt_finds_and_places_breaks() -> None:
    """Pettitt's test finds most breaks and puts them near the true year."""
    config = NetworkConfig(share_two=0)
    s = sum((pooled(f"{_SEED}/pettitt", m, config, rucola.PettittTest(), _NETWORKS) for m in _MODES), Score())

    assert s.hit_rate > 0.7  # noqa: PLR2004
    assert s.exact_share > 0.58  # noqa: PLR2004
    assert s.year_error < 3.2  # noqa: PLR2004


@pytest.mark.slow
def test_snht_finds_small_breaks_in_short_series() -> None:
    """Too high critical values would hide them: with those of rucola 0.1.0, about 35 % are found instead of 45 %."""
    total = Score()
    for mode in _MODES:
        config = NetworkConfig(n_years=30, share_broken=0.3, share_two=0, shift=_SMALL_SHIFTS[mode])
        total += pooled(f"{_SEED}/small", mode, config, rucola.SNHTTest(), _SMALL_NETWORKS)

    assert total.hit_rate > 0.39  # noqa: PLR2004


@pytest.mark.slow
@pytest.mark.parametrize("mode", _MODES)
def test_networks_without_breaks_are_rarely_corrected(mode: Mode) -> None:
    """Gaps, staggered records and a common trend create no false breaks beyond alpha."""
    config = NetworkConfig(share_broken=0, trend=True, gaps=True)
    s = pooled(f"{_SEED}/null", mode, config, rucola.SNHTTest(), _NETWORKS)

    assert s.free == _NETWORKS * config.n_stations
    assert s.false_alarm_rate < 0.1  # noqa: PLR2004
