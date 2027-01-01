"""Tests for rucola._homogeneity — statistical homogeneity tests."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
import pytest

from rucola._homogeneity import (
    _SNHT_CRIT,
    BuishandTest,
    EasterlingPetersonTest,
    PettittTest,
    SNHTTest,
    StarsTest,
    TestResult,
    WorsleyTest,
    _interpolate_crit,
)

if TYPE_CHECKING:
    from rucola._homogeneity import HomogenizationTest

pytestmark = pytest.mark.unit

_ALL_TESTS = [SNHTTest, BuishandTest, PettittTest, WorsleyTest, EasterlingPetersonTest, StarsTest]

N = 40
BREAK_POS = 20
_YEARS = list(range(1980, 1980 + N))
_BREAK_YEAR_TOLERANCE = 2
_MIN_SIGNAL_RATIO = 1.0
_SNHT_CRIT_N10 = 5.637 * 10 / 9  # Khaliq & Ouarda (2007), alpha=0.05, n=10, rescaled to divisor n


def _homogeneous() -> tuple[pl.Series, pl.Series]:
    return pl.Series("q", [1.0] * N), pl.Series("year", _YEARS)


def _with_break(shift: float = 3.0) -> tuple[pl.Series, pl.Series]:
    vals = [1.0 + shift if i < BREAK_POS else 1.0 for i in range(N)]
    return pl.Series("q", vals), pl.Series("year", _YEARS)


@pytest.mark.parametrize("test_cls", _ALL_TESTS)
def test_homogeneous_not_significant(test_cls: type[HomogenizationTest]) -> None:
    """Homogeneous series is not flagged as significant."""
    q, years = _homogeneous()
    assert not test_cls().detect(q, years).is_significant


@pytest.mark.parametrize("test_cls", _ALL_TESTS)
def test_clear_break_significant(test_cls: type[HomogenizationTest]) -> None:
    """Series with a clear step change is flagged as significant."""
    q, years = _with_break()
    assert test_cls().detect(q, years).is_significant


@pytest.mark.parametrize("test_cls", _ALL_TESTS)
def test_break_year_within_two_of_truth(test_cls: type[HomogenizationTest]) -> None:
    """Detected break year is within two years of the true break position."""
    q, years = _with_break()
    result = test_cls().detect(q, years)
    assert abs(result.break_year - (1980 + BREAK_POS)) <= _BREAK_YEAR_TOLERANCE


@pytest.mark.parametrize("test_cls", _ALL_TESTS)
def test_relative_signal_above_one_when_significant(test_cls: type[HomogenizationTest]) -> None:
    """Relative signal exceeds 1.0 when a break is detected."""
    q, years = _with_break()
    result = test_cls().detect(q, years)
    assert result.relative_signal > _MIN_SIGNAL_RATIO


def test_is_inhomogeneous_edge_guard_rejects_near_end() -> None:
    """Break within min_years_from_end of the series end is rejected."""
    test = SNHTTest(min_years_from_end=5)
    q, years = _with_break()
    result = SNHTTest().detect(q, years)
    near_end = replace(result, break_year=result.segment_end - 2, is_significant=True)
    assert not test.is_inhomogeneous(near_end)


def test_is_inhomogeneous_accepts_central_break() -> None:
    """Break well away from both ends is accepted."""
    test = SNHTTest(min_years_from_end=5)
    q, years = _with_break()
    result = SNHTTest().detect(q, years)
    assert result.is_significant
    assert test.is_inhomogeneous(result)


def test_snht_repr() -> None:
    """SNHTTest repr contains the class name, alpha, edge guard, and signal threshold."""
    r = repr(SNHTTest(alpha=0.05))
    assert "SNHTTest" in r
    assert "alpha=0.05" in r
    assert "min_years_from_end=5" in r
    assert "min_relative_signal=1.0" in r


def test_min_relative_signal_rejects_weak_break() -> None:
    """A break below min_relative_signal is rejected even when statistically significant."""
    q, years = _with_break(shift=0.8)  # weak but still significant
    result = SNHTTest().detect(q, years)
    assert result.is_significant
    strict = SNHTTest(min_relative_signal=result.relative_signal + 0.1)
    assert not strict.is_inhomogeneous(result)


_EP_BREAK_POS = 20  # break position in the EP-specific trended test series


def test_easterling_peterson_detects_break_in_trended_series() -> None:
    """EP test detects a break even when a linear trend is present."""
    vals = [float(i) + (3.0 if i >= _EP_BREAK_POS else 0.0) for i in range(40)]
    q = pl.Series("q", vals)
    years = pl.Series("year", list(range(1980, 2020)))
    result = EasterlingPetersonTest().detect(q, years)
    assert result.is_significant
    expected_break = 1980 + _EP_BREAK_POS
    assert abs(result.break_year - expected_break) <= _BREAK_YEAR_TOLERANCE


def test_min_relative_signal_accepts_strong_break() -> None:
    """A break well above min_relative_signal is accepted."""
    q, years = _with_break()
    result = SNHTTest().detect(q, years)
    lenient = SNHTTest(min_relative_signal=result.relative_signal - 0.5)
    assert lenient.is_inhomogeneous(result)


# ── _interpolate_crit boundary conditions ───────────────────────────────────


def test_snht_small_n_clamps_to_minimum_table_entry() -> None:
    """Series shorter than the smallest table entry uses the minimum critical value."""
    q = pl.Series("q", [1.0] * 3 + [3.0] * 3)
    years = pl.Series("year", list(range(2000, 2006)))
    result = SNHTTest().detect(q, years)
    assert result.critical_value == pytest.approx(_SNHT_CRIT_N10)


def test_snht_large_n_clamps_to_maximum_table_entry() -> None:
    """Series longer than the largest table entry uses the maximum critical value."""
    q = pl.Series("q", [1.0] * 2000)
    years = pl.Series("year", list(range(1000, 3000)))
    result = SNHTTest().detect(q, years)
    assert result.critical_value == pytest.approx(_SNHT_CRIT[0.05][1000] * 2000 / 1999)


def test_too_short_series_returns_null_result() -> None:
    """Series below minimum length returns a non-significant result with zero statistic."""
    q = pl.Series("q", [1.0, 2.0, 3.0])
    years = pl.Series("year", [2000, 2001, 2002])
    result = SNHTTest().detect(q, years)
    assert not result.is_significant
    assert result.test_statistic == pytest.approx(0.0)


# ── TestResult serialisation ─────────────────────────────────────────────────


def test_test_result_to_dict_from_dict_roundtrip() -> None:
    """TestResult survives a to_dict / from_dict round-trip."""
    q, years = _with_break()
    result = SNHTTest().detect(q, years)
    loaded = TestResult.from_dict(result.to_dict())
    assert loaded.test_name == result.test_name
    assert loaded.is_significant == result.is_significant
    assert loaded.break_year == result.break_year
    assert loaded.test_statistic == pytest.approx(result.test_statistic)
    assert loaded.critical_value == pytest.approx(result.critical_value)
    assert loaded.series == pytest.approx(result.series)
    assert loaded.years_tested == result.years_tested


# ── relative_signal edge case ────────────────────────────────────────────────


def test_test_result_relative_signal_zero_critical_value() -> None:
    """relative_signal returns 0.0 when critical_value is at or near zero."""
    result = TestResult(
        test_name="snht",
        is_significant=False,
        break_year=2000,
        test_statistic=5.0,
        critical_value=0.0,
        n_years=10,
        segment_start=2000,
        segment_end=2009,
    )
    assert result.relative_signal == pytest.approx(0.0)


# ── invalid alpha ────────────────────────────────────────────────────────────


def test_snht_invalid_alpha_raises() -> None:
    """SNHTTest raises ValueError for an alpha not in its critical-value table."""
    q, years = _with_break()
    with pytest.raises(ValueError, match="alpha"):
        SNHTTest(alpha=0.07).detect(q, years)


def test_buishand_invalid_alpha_raises() -> None:
    """BuishandTest raises ValueError for an alpha not in its critical-value table."""
    q, years = _with_break()
    with pytest.raises(ValueError, match="alpha"):
        BuishandTest(alpha=0.07).detect(q, years)


# ── _interpolate_crit mid-range ──────────────────────────────────────────────


def test_interpolate_crit_midpoint() -> None:
    """Linear interpolation at the midpoint between two table entries equals their mean."""
    table = _SNHT_CRIT[0.05]
    # n=27 is halfway between the entries for n=24 and n=30
    result = _interpolate_crit(table, 27)
    assert result == pytest.approx((table[24] + table[30]) / 2, rel=1e-6)


# ── start-edge guard ─────────────────────────────────────────────────────────


def test_is_inhomogeneous_edge_guard_rejects_near_start() -> None:
    """Break within min_years_from_end of the series start is rejected."""
    test = SNHTTest(min_years_from_end=5)
    q, years = _with_break()
    result = SNHTTest().detect(q, years)
    near_start = replace(result, break_year=result.segment_start + 2, is_significant=True)
    assert not test.is_inhomogeneous(near_start)


# ── all-null Q-series ────────────────────────────────────────────────────────


@pytest.mark.parametrize("test_cls", _ALL_TESTS)
def test_all_null_series_returns_non_significant(test_cls: type[HomogenizationTest]) -> None:
    """Q-series of all nulls produces a non-significant result."""
    q = pl.Series("q", [None] * N, dtype=pl.Float64)
    years = pl.Series("year", _YEARS)
    result = test_cls().detect(q, years)
    assert not result.is_significant


# ── stricter alpha ───────────────────────────────────────────────────────────


def test_snht_alpha_01_critical_value_stricter_than_alpha_05() -> None:
    """SNHT at alpha=0.01 uses a larger critical value than at alpha=0.05 for the same series."""
    q, years = _with_break()
    crit_05 = SNHTTest(alpha=0.05).detect(q, years).critical_value
    crit_01 = SNHTTest(alpha=0.01).detect(q, years).critical_value
    assert crit_01 > crit_05


# ── PettittTest-specific ──────────────────────────────────────────────────────


def _pettitt_u(vals: list[float]) -> list[float]:
    """Compute U_{t,n} directly from its definition, for every split t."""
    return [
        float(sum((after > before) - (after < before) for before in vals[:t] for after in vals[t:]))
        for t in range(1, len(vals))
    ]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("decimals", [0, 6])  # 0 decimals produces ties
def test_pettitt_matches_definition(seed: int, decimals: int) -> None:
    """U statistic and break year match a brute-force evaluation of the definition."""
    rng = random.Random(seed)
    vals = [round(rng.gauss(0, 1) + (1.5 if i >= BREAK_POS else 0.0), decimals) for i in range(N)]
    expected = _pettitt_u(vals)
    k_stat = max(abs(u) for u in expected)

    result = PettittTest().detect(pl.Series("q", vals), pl.Series("year", _YEARS))

    assert result.series == expected
    assert result.test_statistic == k_stat
    assert result.break_year == _YEARS[[abs(u) for u in expected].index(k_stat) + 1]


# ── StarsTest-specific ────────────────────────────────────────────────────────


def test_stars_repr_includes_l() -> None:
    """StarsTest repr contains the class name, l, alpha, edge guard, and signal threshold."""
    r = repr(StarsTest(l=15, alpha=0.05))
    assert "StarsTest" in r
    assert "l=15" in r
    assert "alpha=0.05" in r
    assert "min_years_from_end=5" in r
    assert "min_relative_signal=1.0" in r


def test_stars_invalid_alpha_raises() -> None:
    """StarsTest raises ValueError for an alpha not in its critical-value table."""
    q, years = _with_break()
    with pytest.raises(ValueError, match="alpha"):
        StarsTest(alpha=0.07).detect(q, years)


def test_stars_too_short_series_returns_null() -> None:
    """Series shorter than 2*l returns a non-significant null result."""
    cut_off = 10
    q = pl.Series("q", [1.0] * (2 * cut_off - 1))  # one observation short
    years = pl.Series("year", list(range(2000, 2000 + len(q))))
    result = StarsTest(l=cut_off).detect(q, years)
    assert not result.is_significant
    assert result.test_statistic == pytest.approx(0.0)


def test_stars_alpha_01_critical_value_stricter_than_alpha_05() -> None:
    """StarsTest at alpha=0.01 uses a larger critical value than at alpha=0.05."""
    q, years = _with_break()
    crit_05 = StarsTest(alpha=0.05).detect(q, years).critical_value
    crit_01 = StarsTest(alpha=0.01).detect(q, years).critical_value
    assert crit_01 > crit_05


def test_stars_larger_l_larger_critical_value() -> None:
    """Larger cut-off length l means fewer degrees of freedom and a stricter critical value."""
    q, years = _with_break()
    crit_l5 = StarsTest(l=5).detect(q, years).critical_value
    crit_l10 = StarsTest(l=10).detect(q, years).critical_value
    assert crit_l5 > crit_l10


_STARS_DOUBLE_BREAK_UPPER_BOUND = 1995


def test_stars_minimum_regime_length_prevents_double_detection() -> None:
    """Two breaks closer than l years apart: only the first is detected."""
    cut_off = 10
    # Break at index 10 (value shifts from 0 to 3) and again at index 15 (back to 0).
    # Both breaks are within cut_off=10 of each other, so STARS should only confirm the first.
    vals = [0.0] * 10 + [3.0] * 5 + [0.0] * 15
    q = pl.Series("q", vals)
    years = pl.Series("year", list(range(1980, 1980 + len(vals))))
    result = StarsTest(l=cut_off).detect(q, years)
    # At most one break confirmed; second shift (back to 0) falls within next_check window
    assert result.is_significant
    assert result.break_year < _STARS_DOUBLE_BREAK_UPPER_BOUND  # first break, not the reversion


# ── calibration under the null ───────────────────────────────────────────────

_NULL_SERIES = 2000
_RATE_BOUNDS = (0.035, 0.065)  # alpha = 0.05 ± 3 standard errors
_STARS_RATE_BOUNDS = (0.12, 0.18)  # documented rate for l=10 and 100 years
_PETTITT_RATE_BOUNDS = (0.01, 0.045)  # about 0.02 to 0.033, ± 3 standard errors


def _rejection_rate(test: HomogenizationTest, n: int) -> float:
    """Share of independent Gaussian series of length n that the test flags."""
    rng = random.Random(n)
    years = pl.Series("year", list(range(n)))
    flagged = sum(
        test.detect(pl.Series("q", [rng.gauss(0, 1) for _ in range(n)]), years).is_significant
        for _ in range(_NULL_SERIES)
    )
    return flagged / _NULL_SERIES


@pytest.mark.parametrize("n", [20, 100])
@pytest.mark.parametrize("test_cls", [SNHTTest, BuishandTest, WorsleyTest, EasterlingPetersonTest])
def test_false_positive_rate_close_to_alpha(test_cls: type[HomogenizationTest], n: int) -> None:
    """Without the edge guard, about alpha = 5 % of homogeneous series are flagged."""
    rate = _rejection_rate(test_cls(min_years_from_end=0), n)
    assert _RATE_BOUNDS[0] <= rate <= _RATE_BOUNDS[1]


@pytest.mark.parametrize("n", [20, 100])
def test_pettitt_false_positive_rate_is_below_alpha(n: int) -> None:
    """Pettitt's approximation of the p-value is conservative: fewer than alpha = 5 % are flagged."""
    rate = _rejection_rate(PettittTest(min_years_from_end=0), n)
    assert _PETTITT_RATE_BOUNDS[0] <= rate <= _PETTITT_RATE_BOUNDS[1]


@pytest.mark.parametrize("alpha", [0.2, 0.01])
@pytest.mark.parametrize("test_cls", [WorsleyTest, EasterlingPetersonTest])
def test_false_positive_rate_for_other_alpha(test_cls: type[HomogenizationTest], alpha: float) -> None:
    """Worsley and Easterling-Peterson are calibrated for any alpha."""
    rate = _rejection_rate(test_cls(alpha=alpha, min_years_from_end=0), 50)
    assert 0.6 * alpha <= rate <= 1.4 * alpha


def test_stars_false_positive_rate_grows_with_length() -> None:
    """StarsTest's alpha is per year, as documented: the series-wide rate is higher."""
    assert _STARS_RATE_BOUNDS[0] <= _rejection_rate(StarsTest(), 100) <= _STARS_RATE_BOUNDS[1]


@pytest.mark.parametrize(("n", "published"), [(20, 3.28), (50, 3.16)])
def test_worsley_critical_value_matches_published_table(n: int, published: float) -> None:
    """Close to the 5 % values of Worsley (1979).

    Cited via the R package climtrends (archived from CRAN in 2018), not from the paper itself.
    """
    q = pl.Series("q", [float(i % 3) for i in range(n)])
    crit = WorsleyTest().detect(q, pl.Series("year", list(range(n)))).critical_value
    assert crit == pytest.approx(published, abs=0.06)


# ── Easterling-Peterson degrees of freedom (n - 3) ───────────────────────────


def _trend_residuals(values: list[float]) -> list[float]:
    """Residuals of values after removing a fitted straight line."""
    n = len(values)
    t = [i - (n - 1) / 2 for i in range(n)]
    slope = sum(a * v for a, v in zip(t, values, strict=True)) / sum(a * a for a in t)
    return [v - sum(values) / n - slope * a for v, a in zip(values, t, strict=True)]


def test_easterling_peterson_statistic_has_n_minus_3_degrees_of_freedom() -> None:
    """The statistic is the largest OLS t-value of the step in trend + step regressions."""
    n = 10
    q = [0.3, -0.1, 0.4, 0.0, 0.2, 1.4, 1.1, 1.7, 1.2, 1.6]
    residuals = _trend_residuals(q)
    t_values = []
    for k in range(1, n):
        step = _trend_residuals([float(i >= k) for i in range(n)])
        ssx = sum(x * x for x in step)
        slope = sum(x * r for x, r in zip(step, residuals, strict=True)) / ssx
        rss = sum((r - slope * x) ** 2 for x, r in zip(step, residuals, strict=True))
        t_values.append(abs(slope) / (rss / (n - 3) / ssx) ** 0.5)
    result = EasterlingPetersonTest().detect(pl.Series("q", q), pl.Series("year", list(range(n))))
    assert result.test_statistic == pytest.approx(max(t_values))


def test_easterling_peterson_critical_value_matches_simulation() -> None:
    """The 5 % value for n=10 from 8 million simulated series is 3.944; with n - 2 it would be 3.757."""
    q = pl.Series("q", [float(i % 3) for i in range(10)])
    result = EasterlingPetersonTest().detect(q, pl.Series("year", list(range(10))))
    assert result.critical_value == pytest.approx(3.944, abs=0.02)


# ── Worsley degrees of freedom (n - 2) and invalid alpha ─────────────────────


def test_worsley_statistic_has_n_minus_2_degrees_of_freedom() -> None:
    """The statistic is the largest pooled two-sample t-value over all splits."""
    q = [0.3, -0.1, 0.4, 0.0, 0.2, 1.4, 1.1, 1.7, 1.2, 1.6]
    n = len(q)
    t_values = []
    for k in range(1, n):
        first, second = q[:k], q[k:]
        mean_1, mean_2 = sum(first) / k, sum(second) / (n - k)
        ss = sum((v - mean_1) ** 2 for v in first) + sum((v - mean_2) ** 2 for v in second)
        t_values.append(abs(mean_1 - mean_2) / (ss / (n - 2) * (1 / k + 1 / (n - k))) ** 0.5)
    result = WorsleyTest().detect(pl.Series("q", q), pl.Series("year", list(range(n))))
    assert result.test_statistic == pytest.approx(max(t_values))


def test_worsley_critical_value_matches_simulation() -> None:
    """The 5 % value for n=10 from 8 million simulated series is 3.661; with n - 1 it would be 3.530."""
    q = pl.Series("q", [float(i % 3) for i in range(10)])
    result = WorsleyTest().detect(q, pl.Series("year", list(range(10))))
    assert result.critical_value == pytest.approx(3.661, abs=0.02)


@pytest.mark.parametrize("alpha", [0.0, -0.1, float("nan")])
@pytest.mark.parametrize("test_cls", [WorsleyTest, EasterlingPetersonTest])
def test_non_positive_or_nan_alpha_raises(test_cls: type[HomogenizationTest], alpha: float) -> None:
    """Alpha must be a positive number."""
    q, years = _with_break()
    with pytest.raises(ValueError, match="alpha"):
        test_cls(alpha=alpha).detect(q, years)
