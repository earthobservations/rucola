"""p-values that make the signals of different homogeneity tests comparable.

``TestResult.relative_signal`` (statistic / critical value) cannot be compared
between tests, because their statistics scale differently. The p-value of a
whole series can. It is derived from the fields of a ``TestResult``, so it is
also available for saved results.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from rucola._homogeneity import _BUISHAND_CRIT, _exceedance_probability, _interpolate_crit

if TYPE_CHECKING:
    from collections.abc import Iterable

    from rucola._homogeneity import TestResult

RankBy = Literal["relative_signal", "p_value"]

_MIN_N = 4
_NEAR_ZERO = 1e-12
# 5 % point of the range of a Brownian bridge, the limit of Buishand's R
_KUIPER_CRIT_05 = 1.747


def p_value(result: TestResult) -> float | None:
    """Return the approximate probability of a signal this strong in a homogeneous series.

    It refers to the whole series (the search over all break years is accounted
    for), assuming independent, normally distributed Q-values. A smaller value
    is stronger evidence. It is meant for ranking; whether a result is
    significant is still ``TestResult.is_significant``.

    - SNHT and Worsley: the bound of Worsley (1982) used for Worsley's critical
      values. SNHT's statistic is a monotonic function of Worsley's.
    - Easterling-Peterson: the same bound for its statistic.
    - Pettitt: the approximation of Pettitt (1979). It is conservative: in
      homogeneous series of 20 to 100 years about 3 % have ``p <= 0.05``.
    - Buishand: the distribution of the range of a Brownian bridge, rescaled
      such that the 5 % point matches Buishand's table.

    Returns ``None`` for STARS, whose statistic belongs to single years and has
    no known distribution for a whole series, and for tests not built into
    rucola.
    """
    method = _METHODS.get(result.test_name)
    if method is None:
        return None
    if result.n_years < _MIN_N or result.test_statistic <= 0.0:
        return 1.0
    return min(1.0, max(0.0, method(result)))


def strength(result: TestResult) -> tuple[bool, float, float]:
    """Sort key: results with a p-value come first, by p-value; then by relative signal."""
    p = p_value(result)
    return (p is not None, -p if p is not None else 0.0, result.relative_signal)


def strongest(results: Iterable[TestResult], rank_by: RankBy = "relative_signal") -> TestResult:
    """Return the result with the strongest evidence for a break."""
    results = list(results)
    # Nothing to compare: skip the p-values, which are not free
    if len(results) == 1:
        return results[0]
    return max(results, key=strength if rank_by == "p_value" else lambda r: r.relative_signal)


def _max_t_p(r: float, cosines: tuple[float, ...], df: int) -> float:
    """P(max |t_k| > t), with t given as the correlation r = t / sqrt(df + t^2)."""
    if df <= 0:
        return 1.0
    if r >= 1.0 - _NEAR_ZERO:
        return 0.0
    return _exceedance_probability(r, cosines, df)


def _mean_shift_cosines(n: int) -> tuple[float, ...]:
    return tuple(math.sqrt(k * (n - k - 1) / ((k + 1) * (n - k))) for k in range(1, n - 1))


def _snht(result: TestResult) -> float:
    n = result.n_years
    # T0 = n * r^2, r being the correlation of the series with the best step
    return _max_t_p(math.sqrt(result.test_statistic / n), _mean_shift_cosines(n), n - 2)


def _worsley(result: TestResult) -> float:
    n, t = result.n_years, result.test_statistic
    return _max_t_p(t / math.sqrt(n - 2 + t * t), _mean_shift_cosines(n), n - 2)


def _easterling_peterson(result: TestResult) -> float:
    years = [result.segment_start, *result.years_tested]
    n, t = len(years), result.test_statistic
    if n < _MIN_N:
        return 1.0
    mean = sum(years) / n
    centered = [y - mean for y in years]
    s_tt = sum(y * y for y in centered)
    # Per split: post-break length, its time sum, squared norm of the trend-adjusted step
    steps = []
    for k in range(n - 1):
        m, s_t = n - 1 - k, sum(centered[k + 1 :])
        steps.append((m, s_t, m - m * m / n - s_t * s_t / s_tt))
    cosines = tuple(
        (m_b - m_a * m_b / n - t_a * t_b / s_tt) / math.sqrt(d_a * d_b)
        for (m_a, t_a, d_a), (m_b, t_b, d_b) in pairwise(steps)
        if d_a >= _NEAR_ZERO and d_b >= _NEAR_ZERO
    )
    return _max_t_p(t / math.sqrt(n - 3 + t * t), cosines, n - 3)


def _pettitt(result: TestResult) -> float:
    n, k = result.n_years, result.test_statistic
    return 2.0 * math.exp(-6.0 * k * k / (n**3 + n**2))


def _buishand(result: TestResult) -> float:
    x = result.test_statistic * _KUIPER_CRIT_05 / _interpolate_crit(_BUISHAND_CRIT[0.05], result.n_years)
    if x < 0.4:  # noqa: PLR2004  # the series below converges slowly and the value is 1
        return 1.0
    return 2.0 * sum((4 * j * j * x * x - 1) * math.exp(-2 * j * j * x * x) for j in range(1, 101))


_METHODS = {
    "snht": _snht,
    "worsley": _worsley,
    "easterling_peterson": _easterling_peterson,
    "pettitt": _pettitt,
    "buishand": _buishand,
}
