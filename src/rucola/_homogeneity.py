"""Statistical tests for detecting single breakpoints in climate series."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl

_NEAR_ZERO = 1e-12
_MIN_YEARS = 4  # minimum valid observations for any test
_MAX_LEFT_OUT = 2  # values per series end that may be left out to look past a peak near that end

# ── Two-tailed t-distribution critical values ─────────────────────────────────
# Used by StarsTest (Rodionov 2004).  Keyed by alpha then degrees of freedom.
_T_CRIT: dict[float, dict[int, float]] = {
    0.05: {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        11: 2.201,
        12: 2.179,
        13: 2.160,
        14: 2.145,
        15: 2.131,
        16: 2.120,
        17: 2.110,
        18: 2.101,
        19: 2.093,
        20: 2.086,
        25: 2.060,
        30: 2.042,
        40: 2.021,
        50: 2.009,
        60: 2.000,
        80: 1.990,
        100: 1.984,
        120: 1.980,
    },
    0.01: {
        1: 63.657,
        2: 9.925,
        3: 5.841,
        4: 4.604,
        5: 4.032,
        6: 3.707,
        7: 3.499,
        8: 3.355,
        9: 3.250,
        10: 3.169,
        11: 3.106,
        12: 3.055,
        13: 3.012,
        14: 2.977,
        15: 2.947,
        16: 2.921,
        17: 2.898,
        18: 2.878,
        19: 2.861,
        20: 2.845,
        25: 2.787,
        30: 2.750,
        40: 2.704,
        50: 2.678,
        60: 2.660,
        80: 2.639,
        100: 2.626,
        120: 2.617,
    },
    0.10: {
        1: 6.314,
        2: 2.920,
        3: 2.353,
        4: 2.132,
        5: 2.015,
        6: 1.943,
        7: 1.895,
        8: 1.860,
        9: 1.833,
        10: 1.812,
        11: 1.796,
        12: 1.782,
        13: 1.771,
        14: 1.761,
        15: 1.753,
        16: 1.746,
        17: 1.740,
        18: 1.734,
        19: 1.729,
        20: 1.725,
        25: 1.708,
        30: 1.697,
        40: 1.684,
        50: 1.676,
        60: 1.671,
        80: 1.664,
        100: 1.660,
        120: 1.658,
    },
}

# ── SNHT critical values ─────────────────────────────────────────────────────
# Simulated values of Khaliq & Ouarda (2007), Int. J. Climatol. 27:681-687,
# doi:10.1002/joc.1438.  Cited via the R package `climtrends` (data set
# SNHT.Critical.Values; archived from CRAN in 2018), not taken from the paper
# itself.  They refer to a statistic standardised with
# the sample standard deviation (divide by n-1).  SNHTTest divides by n, which
# makes its statistic larger by exactly n/(n-1), so _snht_crit rescales them.
# benchmarks/critical_values.py checks the rescaled values by simulation.
_SNHT_CRIT: dict[float, dict[int, float]] = {
    0.05: {
        10: 5.637,
        12: 6.068,
        14: 6.402,
        16: 6.674,
        18: 6.899,
        20: 7.089,
        24: 7.400,
        30: 7.747,
        36: 8.009,
        40: 8.151,
        50: 8.432,
        60: 8.647,
        70: 8.814,
        80: 8.951,
        90: 9.067,
        100: 9.167,
        125: 9.365,
        150: 9.519,
        200: 9.741,
        250: 9.898,
        300: 10.020,
        400: 10.202,
        500: 10.330,
        750: 10.547,
        1000: 10.692,
    },
    0.01: {
        10: 6.769,
        12: 7.459,
        14: 8.001,
        16: 8.440,
        18: 8.807,
        20: 9.113,
        24: 9.609,
        30: 10.153,
        36: 10.552,
        40: 10.771,
        50: 11.193,
        60: 11.498,
        70: 11.737,
        80: 11.928,
        90: 12.089,
        100: 12.228,
        125: 12.488,
        150: 12.694,
        200: 12.982,
        250: 13.175,
        300: 13.326,
        400: 13.542,
        500: 13.690,
        750: 13.947,
        1000: 14.105,
    },
    0.10: {
        10: 4.964,
        12: 5.288,
        14: 5.540,
        16: 5.749,
        18: 5.922,
        20: 6.070,
        24: 6.315,
        30: 6.592,
        36: 6.803,
        40: 6.921,
        50: 7.154,
        60: 7.333,
        70: 7.475,
        80: 7.591,
        90: 7.692,
        100: 7.778,
        125: 7.952,
        150: 8.086,
        200: 8.286,
        250: 8.429,
        300: 8.540,
        400: 8.706,
        500: 8.828,
        750: 9.033,
        1000: 9.168,
    },
}

# ── Buishand R critical values (Buishand 1982, Table 1) ──────────────────────
# R = (max S_k − min S_k) / (√n · σ),  σ = population std
# n > 100 values are linearly interpolated on 1/√n toward the asymptotic limit.
_BUISHAND_CRIT: dict[float, dict[int, float]] = {
    0.05: {10: 1.28, 20: 1.43, 30: 1.50, 40: 1.53, 50: 1.55, 100: 1.62, 200: 1.66, 500: 1.69, 1000: 1.71},
    0.01: {10: 1.38, 20: 1.60, 30: 1.70, 40: 1.74, 50: 1.78, 100: 1.86, 200: 1.90, 500: 1.94, 1000: 1.96},
    0.10: {10: 1.21, 20: 1.34, 30: 1.40, 40: 1.42, 50: 1.44, 100: 1.50, 200: 1.54, 500: 1.57, 1000: 1.58},
}


def _interpolate_crit(table: dict[int, float], n: int) -> float:
    ns = sorted(table)
    if n <= ns[0]:
        return table[ns[0]]
    if n >= ns[-1]:
        return table[ns[-1]]
    for i in range(len(ns) - 1):
        if ns[i] <= n <= ns[i + 1]:
            t0, t1 = table[ns[i]], table[ns[i + 1]]
            return t0 + (t1 - t0) * (n - ns[i]) / (ns[i + 1] - ns[i])
    return table[ns[-1]]


def _snht_crit(n: int, alpha: float) -> float:
    """Return the SNHT critical value on the scale of SNHTTest's statistic."""
    table = _SNHT_CRIT[alpha]
    n = max(n, min(table))
    return _interpolate_crit(table, n) * n / (n - 1)


# ── Critical values for a maximum over step positions ────────────────────────
# Used by WorsleyTest and EasterlingPetersonTest.  Both statistics are
# increasing functions of max_k |r_k|, where r_k is the correlation between the
# (mean- or trend-adjusted) series and the adjusted step at split k.  For
# independent Gaussian noise the normalised series is uniform on a unit sphere
# of dimension df + 1.  P(max_k |r_k| > r) is P(|r_1| > r) plus, for each
# further split, the probability of newly exceeding r there.  Two estimates of
# that term are used, whichever is smaller:
#
# 1. Worsley (1982), Biometrika 69:297-302 (improved Bonferroni, an upper
#    bound): P(|r_{k+1}| > r, |r_k| <= r).  With phi the angle between the two
#    steps and F(x) = int_0^x (1 - r^2 / cos^2 u)^((df - 1) / 2) du this is
#    (2 / pi) * [F(phi / 2) + F(pi / 2 - phi / 2) - F(pi / 2)].
# 2. Siegmund's correction for discrete time, which matters for long series
#    because the bound counts repeated crossings:
#    f(r) * r * (1 - rho) * nu(t * sqrt(2 * (1 - rho))), where f is the density
#    of |r_k|, rho = cos(phi), t the t-statistic belonging to r, and nu the
#    approximation of Siegmund & Yakir (2007), The Statistics of Gene Mapping.
#    This term, and taking the smaller of the two, was checked only by
#    simulation, not against the book.
#
# Estimate 2 is only used above _SMALL_DF degrees of freedom; below that the
# bound alone is close to exact.  benchmarks/critical_values.py checks the
# resulting false-positive rates by simulation.
_QUADRATURE_STEPS = 512
_BISECTION_STEPS = 50
_SMALL_DF = 10


def _siegmund_nu(x: float) -> float:
    half_cdf = math.erf(x / (2 * math.sqrt(2))) / 2  # Phi(x / 2) - 1 / 2
    density = math.exp(-x * x / 8) / math.sqrt(2 * math.pi)  # phi(x / 2)
    return (2 / x) * half_cdf / ((x / 2) * (half_cdf + 0.5) + density)


def _exceedance_probability(r: float, cosines: tuple[float, ...], df: int) -> float:
    """Approximate P(max_k |r_k| > r) for the steps described by *cosines*."""
    support = math.acos(r)  # the integrand of F vanishes beyond this angle
    width = support / _QUADRATURE_STEPS
    cumulative = [0.0]
    for i in range(_QUADRATURE_STEPS):
        c = math.cos((i + 0.5) * width)
        cumulative.append(cumulative[-1] + max(0.0, 1.0 - (r / c) ** 2) ** ((df - 1) / 2) * width)

    def integral(x: float) -> float:
        if x >= support:
            return cumulative[-1]
        i = min(int(x / width), _QUADRATURE_STEPS - 1)
        return cumulative[i] + (cumulative[i + 1] - cumulative[i]) * (x / width - i)

    density = t_value = 0.0
    if df > _SMALL_DF:
        norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
        density = 2 * norm * (1.0 - r * r) ** ((df - 2) / 2)
        t_value = r * math.sqrt(df / (1.0 - r * r))

    total = 2 / math.pi * cumulative[-1]  # P(|r_1| > r)
    for cosine in cosines:
        rho = min(1.0, abs(cosine))
        half = math.acos(rho) / 2
        term = 2 / math.pi * (integral(half) + integral(math.pi / 2 - half) - cumulative[-1])
        x = t_value * math.sqrt(2 * (1.0 - rho))
        if x > 0:
            term = min(term, density * r * (1.0 - rho) * _siegmund_nu(x))
        total += term
    return total


@lru_cache(maxsize=256)  # many series share the same years
def _max_t_crit(cosines: tuple[float, ...], df: int, alpha: float) -> float:
    """Critical value of max_k |t_k|, each t_k having *df* degrees of freedom.

    *cosines* holds the correlation between each pair of neighbouring steps.
    """
    if not alpha > 0:  # also rejects nan
        msg = f"alpha must be positive, got {alpha}"
        raise ValueError(msg)
    low, high = 0.0, 1.0
    for _ in range(_BISECTION_STEPS):
        mid = (low + high) / 2
        if _exceedance_probability(mid, cosines, df) > alpha:
            low = mid
        else:
            high = mid
    r = min(high, 1.0 - _NEAR_ZERO)
    return r * math.sqrt(df / (1.0 - r * r))


@dataclass
class TestResult:
    """Result of one homogeneity test on a Q-series.

    ``segment_start``, ``segment_end``, ``n_years``, ``series`` and ``years_tested``
    describe the values that were tested. ``run()`` may leave out up to two values
    at each end of a series, see the algorithm guide.
    """

    test_name: str
    is_significant: bool
    break_year: int
    test_statistic: float
    critical_value: float
    n_years: int
    segment_start: int
    segment_end: int
    series: list[float] = field(default_factory=list)
    years_tested: list[int] = field(default_factory=list)

    @property
    def relative_signal(self) -> float:
        """Test statistic divided by critical value; > 1.0 means significant."""
        return self.test_statistic / self.critical_value if self.critical_value > _NEAR_ZERO else 0.0

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        return {
            "test_name": self.test_name,
            "is_significant": self.is_significant,
            "break_year": self.break_year,
            "test_statistic": self.test_statistic,
            "critical_value": self.critical_value,
            "n_years": self.n_years,
            "segment_start": self.segment_start,
            "segment_end": self.segment_end,
            "series": self.series,
            "years_tested": self.years_tested,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TestResult:
        return cls(**d)


class HomogenizationTest(ABC):
    """Abstract base for single-breakpoint homogeneity tests.

    All tests operate on a pre-computed Q-series (output of compute_q_series).
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_years_from_end: int = 5,
        min_relative_signal: float = 1.0,
    ) -> None:
        """Initialise with significance level, edge-effect guard, and signal threshold.

        Parameters
        ----------
        alpha :
            Significance level for the hypothesis test (default: 0.05).
        min_years_from_end :
            Breaks within this many years of either series end are rejected
            (Hawkins 1977 edge effect, default: 5). If such a break has at most
            two values beyond it, ``run()`` repeats the test without them, so
            that they do not hide a break further inside the series.
        min_relative_signal :
            Minimum ratio of test statistic to critical value required to accept
            a break (default: 1.0, i.e. any significant result). Raise above 1.0
            to require a stronger signal and reduce false positives.

        """
        self.alpha = alpha
        self.min_years_from_end = min_years_from_end
        self.min_relative_signal = min_relative_signal

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in result records."""

    @abstractmethod
    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Run the test and return a result."""

    def is_inhomogeneous(self, result: TestResult) -> bool:
        """Return True if result passes significance, edge-effect, and signal-strength checks."""
        if not result.is_significant:
            return False
        if result.relative_signal < self.min_relative_signal:
            return False
        years_from_start = result.break_year - result.segment_start
        years_from_end = result.segment_end - result.break_year + 1
        return years_from_start >= self.min_years_from_end and years_from_end >= self.min_years_from_end

    def detect_past_edges(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Run the test and, if outlying values at an end hide a break, run it again without them.

        This applies if the break is significant but rejected by
        :meth:`is_inhomogeneous` and within ``min_years_from_end`` of an end,
        with at most two values between it and that end. The test then
        runs again without them, at most two values per end in total. The new
        result is returned if it passes :meth:`is_inhomogeneous`; its segment and
        ``n_years`` refer to the shortened series. Otherwise the result for the
        whole series is returned.

        Longer edge segments are not left out: what remains of a shift there is
        often found again just outside the guard.
        """
        full = result = self.detect(q_series, years)
        valid = q_series.is_not_null()
        q, t = q_series.filter(valid), years.filter(valid)
        n = q.len()
        start, stop = 0, n
        while result.is_significant and not self.is_inhomogeneous(result):
            split = int((t < result.break_year).sum())
            if result.break_year - result.segment_start < self.min_years_from_end:
                new_start, new_stop = split, stop
            elif result.segment_end - result.break_year + 1 < self.min_years_from_end:
                new_start, new_stop = start, split
            else:
                break
            if (
                (new_start, new_stop) == (start, stop)
                or max(new_start, n - new_stop) > _MAX_LEFT_OUT
                or new_stop - new_start < 2 * self.min_years_from_end
            ):
                return full
            start, stop = new_start, new_stop
            result = self.detect(q[start:stop], t[start:stop])
        return result if self.is_inhomogeneous(result) else full

    def __repr__(self) -> str:
        """Return short summary string."""
        return (
            f"{self.__class__.__name__}("
            f"alpha={self.alpha}, "
            f"min_years_from_end={self.min_years_from_end}, "
            f"min_relative_signal={self.min_relative_signal})"
        )


class SNHTTest(HomogenizationTest):
    r"""Standard Normal Homogeneity Test (Alexandersson 1986).

    Scans every candidate split *m* and maximises a likelihood-ratio statistic
    over the standardised series $z_i = (q_i - \bar{q}) / \hat{\sigma}$,
    where $\hat{\sigma}$ is the standard deviation with divisor $n$:

    $$T_0 = \max_{1 \le m < n} \left[\, m\, \bar{z}_1^{\,2}
        + (n - m)\, \bar{z}_2^{\,2} \,\right]$$

    where $\bar{z}_1 = \tfrac{1}{m}\sum_{i=1}^{m} z_i$ and
    $\bar{z}_2 = \tfrac{1}{n-m}\sum_{i=m+1}^{n} z_i$ are the segment means.
    Uses the simulated critical values of Khaliq & Ouarda (2007), rescaled by
    $n / (n - 1)$ to match the divisor above, at alpha ∈ {0.01, 0.05, 0.10}.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_years_from_end: int = 5,
        min_relative_signal: float = 1.0,
    ) -> None:
        """Initialise; raise immediately if alpha is not in the critical-value table."""
        super().__init__(alpha=alpha, min_years_from_end=min_years_from_end, min_relative_signal=min_relative_signal)
        if alpha not in _SNHT_CRIT:
            msg = f"SNHT: alpha must be one of {sorted(_SNHT_CRIT)}, got {alpha}"
            raise ValueError(msg)

    @property
    def name(self) -> str:
        """Return test name."""
        return "snht"

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Apply SNHT to q_series and return a TestResult."""
        rows = [(q, int(y)) for q, y in zip(q_series.to_list(), years.to_list(), strict=True) if q is not None]
        n = len(rows)
        seg_start = rows[0][1] if rows else (int(years[0]) if len(years) > 0 else 0)
        seg_end = rows[-1][1] if rows else (int(years[-1]) if len(years) > 0 else 0)
        crit = _snht_crit(n, self.alpha)

        null = TestResult(
            test_name=self.name,
            is_significant=False,
            break_year=seg_start,
            test_statistic=0.0,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
        )
        if n < _MIN_YEARS:
            return null

        q_vals = [r[0] for r in rows]
        y_vals = [r[1] for r in rows]

        q_mean = sum(q_vals) / n
        q_std = math.sqrt(sum((q - q_mean) ** 2 for q in q_vals) / n)
        if q_std < _NEAR_ZERO:
            return null

        z = [(q - q_mean) / q_std for q in q_vals]
        cumsum = [0.0] * (n + 1)
        for i, zi in enumerate(z):
            cumsum[i + 1] = cumsum[i] + zi

        t_vals: list[float] = []
        for m in range(1, n):
            z1 = cumsum[m] / m
            z2 = (cumsum[n] - cumsum[m]) / (n - m)
            t_vals.append(m * z1 * z1 + (n - m) * z2 * z2)

        t0 = max(t_vals)
        m_opt = t_vals.index(t0) + 1
        break_year = y_vals[m_opt]

        return TestResult(
            test_name=self.name,
            is_significant=t0 > crit,
            break_year=break_year,
            test_statistic=t0,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
            series=t_vals,
            years_tested=y_vals,
        )


class BuishandTest(HomogenizationTest):
    r"""Buishand range test (Buishand 1982).

    Built on cumulative deviations $S_k = \sum_{i=1}^{k}(q_i - \bar{q})$.
    Under the null these form a bridge anchored at $S_0 = S_n = 0$; a break
    pulls the bridge away from zero, inflating its range:

    $$R = \frac{\max_k S_k - \min_k S_k}{\sqrt{n}\, \hat{\sigma}}$$

    The break is located at $k^\star = \arg\max_k |S_k|$.
    Uses tabulated critical values at alpha ∈ {0.01, 0.05, 0.10}.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_years_from_end: int = 5,
        min_relative_signal: float = 1.0,
    ) -> None:
        """Initialise; raise immediately if alpha is not in the critical-value table."""
        super().__init__(alpha=alpha, min_years_from_end=min_years_from_end, min_relative_signal=min_relative_signal)
        if alpha not in _BUISHAND_CRIT:
            msg = f"Buishand: alpha must be one of {sorted(_BUISHAND_CRIT)}, got {alpha}"
            raise ValueError(msg)

    @property
    def name(self) -> str:
        """Return test name."""
        return "buishand"

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Apply Buishand range test to q_series and return a TestResult."""
        rows = [(q, int(y)) for q, y in zip(q_series.to_list(), years.to_list(), strict=True) if q is not None]
        n = len(rows)
        seg_start = rows[0][1] if rows else (int(years[0]) if len(years) > 0 else 0)
        seg_end = rows[-1][1] if rows else (int(years[-1]) if len(years) > 0 else 0)
        crit = _interpolate_crit(_BUISHAND_CRIT[self.alpha], n)

        null = TestResult(
            test_name=self.name,
            is_significant=False,
            break_year=seg_start,
            test_statistic=0.0,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
        )
        if n < _MIN_YEARS:
            return null

        q_vals = [r[0] for r in rows]
        y_vals = [r[1] for r in rows]

        q_mean = sum(q_vals) / n
        q_std = math.sqrt(sum((q - q_mean) ** 2 for q in q_vals) / n)
        if q_std < _NEAR_ZERO:
            return null

        # cumulative deviations S_k for k = 1, …, n
        s_vals: list[float] = []
        running = 0.0
        for q in q_vals:
            running += q - q_mean
            s_vals.append(running)

        r_stat = (max(s_vals) - min(s_vals)) / (math.sqrt(n) * q_std)

        # break point: last year of pre-break segment → first year of post-break
        k_star = max(range(n), key=lambda k: abs(s_vals[k]))
        break_year = y_vals[k_star + 1] if k_star + 1 < n else y_vals[-1]

        return TestResult(
            test_name=self.name,
            is_significant=r_stat > crit,
            break_year=break_year,
            test_statistic=r_stat,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
            series=s_vals,
            years_tested=y_vals,
        )


class PettittTest(HomogenizationTest):
    r"""Pettitt test (Pettitt 1979).

    Non-parametric rank test based on the Mann–Whitney statistic.  For each
    candidate split *t* it counts whether values after the split tend to be
    larger or smaller than values before:

    $$U_{t,n} = \sum_{i=1}^{t} \sum_{j=t+1}^{n} \operatorname{sgn}(q_j - q_i),
        \qquad K = \max_{1 \le t < n} |U_{t,n}|$$

    Because it uses signs rather than magnitudes, the test is robust to
    outliers and to non-normal distributions.  The p-value is approximated
    analytically as $p \approx 2 \exp\!\bigl(-6K^2 / (n^3 + n^2)\bigr)$,
    so any $\alpha > 0$ is supported.
    """

    @property
    def name(self) -> str:
        """Return test name."""
        return "pettitt"

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Apply Pettitt test to q_series and return a TestResult."""
        rows = [(q, int(y)) for q, y in zip(q_series.to_list(), years.to_list(), strict=True) if q is not None]
        n = len(rows)
        seg_start = rows[0][1] if rows else (int(years[0]) if len(years) > 0 else 0)
        seg_end = rows[-1][1] if rows else (int(years[-1]) if len(years) > 0 else 0)
        # K_crit from p = alpha: K_crit = sqrt(−ln(α/2) · (n³+n²) / 6)
        k_crit = math.sqrt(-math.log(self.alpha / 2) * (n**3 + n**2) / 6) if n >= _MIN_YEARS else 0.0

        null = TestResult(
            test_name=self.name,
            is_significant=False,
            break_year=seg_start,
            test_statistic=0.0,
            critical_value=k_crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
        )
        if n < _MIN_YEARS:
            return null

        q_vals = [r[0] for r in rows]
        y_vals = [r[1] for r in rows]

        # U_{t,n} = Σ_{i<t} Σ_{j≥t} sgn(x_j − x_i)  for t = 1, …, n−1
        u_vals: list[float] = []
        u = 0.0
        for t in range(1, n):
            # incremental update: U_t = U_{t-1} + Σ_{j=0}^{n-1} sgn(x_j − x_{t-1}).
            # Summing over all j adds the pairs with later values and removes the
            # pairs with earlier values that U_{t-1} still counted.
            x_new = q_vals[t - 1]
            for x_j in q_vals:
                diff = x_j - x_new
                u += 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)
            u_vals.append(u)

        k_stat = max(abs(u) for u in u_vals)
        t_star = max(range(len(u_vals)), key=lambda t: abs(u_vals[t]))
        break_year = y_vals[t_star + 1] if t_star + 1 < n else y_vals[-1]

        return TestResult(
            test_name=self.name,
            is_significant=k_stat > k_crit,
            break_year=break_year,
            test_statistic=k_stat,
            critical_value=k_crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
            series=u_vals,
            years_tested=y_vals[1:],
        )


class WorsleyTest(HomogenizationTest):
    r"""Worsley likelihood ratio test (Worsley 1979).

    Maximum standardised two-sample t-statistic over all candidate change
    points $k$:

    $$W = \max_{1 \le k < n} \left| \sqrt{\frac{k\,(n-k)}{n}}
        \cdot \frac{\bar{q}_{1:k} - \bar{q}_{k+1:n}}{s_p} \right|$$

    where $s_p$ is the pooled standard deviation of the two segments.
    Each term is a t-statistic with $n-2$ degrees of freedom.  Critical values
    are computed from the improved Bonferroni bound of Worsley (1982), which
    accounts for the correlation between neighbouring splits, tightened for
    long series with Siegmund's discrete-time correction.  They support any
    $\alpha > 0$.
    """

    @property
    def name(self) -> str:
        """Return test name."""
        return "worsley"

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Apply Worsley test to q_series and return a TestResult."""
        rows = [(q, int(y)) for q, y in zip(q_series.to_list(), years.to_list(), strict=True) if q is not None]
        n = len(rows)
        seg_start = rows[0][1] if rows else (int(years[0]) if len(years) > 0 else 0)
        seg_end = rows[-1][1] if rows else (int(years[-1]) if len(years) > 0 else 0)
        crit = 0.0
        if n >= _MIN_YEARS:
            cosines = tuple(math.sqrt(k * (n - k - 1) / ((k + 1) * (n - k))) for k in range(1, n - 1))
            crit = _max_t_crit(cosines, n - 2, self.alpha)

        null = TestResult(
            test_name=self.name,
            is_significant=False,
            break_year=seg_start,
            test_statistic=0.0,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
        )
        if n < _MIN_YEARS:
            return null

        q_vals = [r[0] for r in rows]
        y_vals = [r[1] for r in rows]

        # O(n) running sums for means and sum-of-squares
        cum_x = [0.0] * (n + 1)
        cum_x2 = [0.0] * (n + 1)
        for i, x in enumerate(q_vals):
            cum_x[i + 1] = cum_x[i] + x
            cum_x2[i + 1] = cum_x2[i] + x * x

        total_x = cum_x[n]
        total_x2 = cum_x2[n]

        t_vals: list[float] = []
        for k in range(1, n):
            n1, n2 = k, n - k
            s1 = cum_x[k]
            s2 = total_x - s1
            ss1 = cum_x2[k] - s1 * s1 / n1
            ss2 = (total_x2 - cum_x2[k]) - s2 * s2 / n2
            pooled_var = (ss1 + ss2) / (n - 2)
            if pooled_var < _NEAR_ZERO:
                t_vals.append(0.0)
                continue
            t_k = math.sqrt(n1 * n2 / n) * (s1 / n1 - s2 / n2) / math.sqrt(pooled_var)
            t_vals.append(abs(t_k))

        w_stat = max(t_vals)
        k_star = t_vals.index(w_stat)
        break_year = y_vals[k_star + 1] if k_star + 1 < n else y_vals[-1]

        return TestResult(
            test_name=self.name,
            is_significant=w_stat > crit,
            break_year=break_year,
            test_statistic=w_stat,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
            series=t_vals,
            years_tested=y_vals[1:],
        )


class EasterlingPetersonTest(HomogenizationTest):
    r"""Easterling–Peterson two-phase regression test (Easterling & Peterson 1995).

    For each candidate break $k$, fits a linear trend plus a step:

    $$q_i = a + b\, t_i + c \cdot \mathbf{1}_{i > k} + \varepsilon_i$$

    The step change $c$ is tested via its OLS t-statistic $t_k(c)$, and the
    test statistic is the maximum absolute value over all candidate breaks:

    $$T = \max_{1 \le k < n} |t_k(c)|$$

    Unlike mean-shift tests, the linear trend term $b$ prevents a real trend
    from being mistaken for a break — useful for temperature series.
    Each $t_k(c)$ has $n-3$ degrees of freedom.  Critical values use the same
    approximation as [`WorsleyTest`][rucola.WorsleyTest], with the
    correlation between neighbouring steps taken after removing the trend, and
    support any $\alpha > 0$.
    """

    @property
    def name(self) -> str:
        """Return test name."""
        return "easterling_peterson"

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Apply Easterling–Peterson test to q_series and return a TestResult."""
        rows = [(q, int(y)) for q, y in zip(q_series.to_list(), years.to_list(), strict=True) if q is not None]
        n = len(rows)
        seg_start = rows[0][1] if rows else (int(years[0]) if len(years) > 0 else 0)
        seg_end = rows[-1][1] if rows else (int(years[-1]) if len(years) > 0 else 0)
        crit = 0.0  # depends on the years, computed below

        null = TestResult(
            test_name=self.name,
            is_significant=False,
            break_year=seg_start,
            test_statistic=0.0,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
        )
        if n < _MIN_YEARS:
            return null

        q_vals = [r[0] for r in rows]
        y_vals = [r[1] for r in rows]

        # Center time axis so that X'X has zero off-diagonal in the (1,2) block,
        # which simplifies the 3×3 normal equations considerably.
        t_mean = sum(y_vals) / n
        t_c = [y - t_mean for y in y_vals]

        s_tt = sum(tc * tc for tc in t_c)
        if s_tt < _NEAR_ZERO:
            return null

        s_y = sum(q_vals)
        s_ty = sum(tc * q for tc, q in zip(t_c, q_vals, strict=True))
        s_yy = sum(q * q for q in q_vals)
        # RSS under H0 (single linear trend, no break)
        r0 = s_yy - s_y * s_y / n - s_ty * s_ty / s_tt

        # Initialise running sums for post-break segment {1, …, n-1} (k = 0)
        s_z: float = n - 1
        s_tz: float = sum(t_c[1:])
        s_zy: float = sum(q_vals[1:])

        t_stats: list[float] = []
        # (post-break length, its time sum, squared norm) of each trend-adjusted step
        steps: list[tuple[float, float, float]] = []
        for k in range(n - 1):
            if k > 0:
                s_z -= 1
                s_tz -= t_c[k]
                s_zy -= q_vals[k]

            denom_c = s_z - s_z * s_z / n - s_tz * s_tz / s_tt
            steps.append((s_z, s_tz, denom_c))
            if denom_c < _NEAR_ZERO:
                t_stats.append(0.0)
                continue

            numer_c = s_zy - s_z * s_y / n - s_tz * s_ty / s_tt
            rss = r0 - numer_c * numer_c / denom_c
            if rss < 0:
                rss = 0.0

            df = n - 3
            if df <= 0 or rss < _NEAR_ZERO:
                t_stats.append(0.0)
                continue

            t_k = numer_c / math.sqrt(denom_c * rss / df)
            t_stats.append(abs(t_k))

        if not t_stats:
            return null

        cosines = tuple(
            (m_b - m_a * m_b / n - t_a * t_b / s_tt) / math.sqrt(d_a * d_b)
            for (m_a, t_a, d_a), (m_b, t_b, d_b) in pairwise(steps)
            if d_a >= _NEAR_ZERO and d_b >= _NEAR_ZERO
        )
        crit = _max_t_crit(cosines, n - 3, self.alpha)

        t_max = max(t_stats)
        k_opt = t_stats.index(t_max)
        break_year = y_vals[k_opt + 1] if k_opt + 1 < n else y_vals[-1]

        return TestResult(
            test_name=self.name,
            is_significant=t_max > crit,
            break_year=break_year,
            test_statistic=t_max,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
            series=t_stats,
            years_tested=y_vals[1:],
        )


class StarsTest(HomogenizationTest):
    r"""STARS: Sequential T-test Analysis of Regime Shifts (Rodionov 2004).

    Scans the Q-series sequentially and declares a regime shift at year *j* when
    the Regime Shift Index (RSI) stays consistently positive (or negative) over
    the following *l* years.  Unlike the other tests that maximise a global
    statistic, STARS propagates a running regime mean, so it is sensitive to
    shifts that accumulate gradually across the series rather than appearing as a
    single dominant peak.

    Variance is estimated from the mean-square successive differences (MSSD),
    which is robust to the very breaks being detected:

    $$\hat{\sigma}^2 = \frac{1}{2(n-1)} \sum_{t=1}^{n-1}(x_{t+1} - x_t)^2$$

    The minimum detectable mean shift is $\delta = t_{\text{crit}} \cdot
    \hat{\sigma} \sqrt{2/l}$, where $t_{\text{crit}}$ is the two-tailed
    t-distribution critical value for $\nu = 2(l-1)$ degrees of freedom.

    A shift at year *j* is confirmed when the RSI

    $$\text{RSI}(k) = \sum_{t=j}^{k}
        \frac{x_t - (\bar{x}_{\text{prev}} \pm \delta)}{\hat{\sigma}\, l}$$

    does not change sign for all $k \in [j,\, j+l-1]$.  If multiple
    shifts are confirmed, the one with the largest t-statistic is returned as
    the primary break year.

    !!! warning "``alpha`` is not the false-positive rate of the test"
        As in Rodionov (2004), ``alpha`` sets the threshold $\delta$ that each
        single year is compared with.  Nothing corrects for the number of years
        scanned, so the chance of reporting at least one shift in a
        homogeneous series grows with its length.  Simulated with independent
        Gaussian noise, ``alpha=0.05`` and ``l=10``,
        it is about 0.01 for 20 years, 0.11 for 50, 0.15 for 100 and 0.17 for
        150 years (``benchmarks/critical_values.py``).  Use a smaller
        ``alpha``, a larger ``min_relative_signal`` or a consensus with other
        tests if this matters.

        The first regime mean is the plain mean of the first ``l`` values, so
        outlying values there can create a false shift: it did in about 60 % of
        simulated homogeneous series of 50 years with two values raised or
        lowered by 6 standard deviations in the first two years.

    Parameters
    ----------
    l :
        Cut-off length in years — the minimum regime duration and the RSI
        confirmation window.  Sets $\nu = 2(l-1)$ degrees of freedom
        for the t-test.  Typical values for annual climate data: 10–15.
    alpha :
        Significance level of the per-year threshold, not of the whole series
        (see the warning above).  Supported: ``{0.01, 0.05, 0.10}``.
    min_years_from_end :
        Inherited edge-effect guard (default: 5).
    min_relative_signal :
        Minimum ratio of the confirmed t-statistic to the critical value
        (default: 1.0).

    References
    ----------
    Rodionov, S. N. (2004): A sequential algorithm for testing climate regime
    shifts. *Geophys. Res. Lett.*, 31, L09204.
    https://doi.org/10.1029/2004GL019448

    """

    def __init__(
        self,
        l: int = 10,  # noqa: E741
        alpha: float = 0.05,
        min_years_from_end: int = 5,
        min_relative_signal: float = 1.0,
    ) -> None:
        """Initialise with cut-off length, significance level, and edge-guard settings."""
        super().__init__(alpha=alpha, min_years_from_end=min_years_from_end, min_relative_signal=min_relative_signal)
        self.l = l
        if alpha not in _T_CRIT:
            msg = f"StarsTest: alpha must be one of {sorted(_T_CRIT)}, got {alpha}"
            raise ValueError(msg)

    @property
    def name(self) -> str:
        """Return test name."""
        return "stars"

    def __repr__(self) -> str:
        """Return short summary string."""
        return (
            f"{self.__class__.__name__}("
            f"l={self.l}, "
            f"alpha={self.alpha}, "
            f"min_years_from_end={self.min_years_from_end}, "
            f"min_relative_signal={self.min_relative_signal})"
        )

    def detect(self, q_series: pl.Series, years: pl.Series) -> TestResult:
        """Apply STARS to q_series and return a TestResult."""
        rows = [(q, int(y)) for q, y in zip(q_series.to_list(), years.to_list(), strict=True) if q is not None]
        n = len(rows)
        seg_start = rows[0][1] if rows else (int(years[0]) if len(years) > 0 else 0)
        seg_end = rows[-1][1] if rows else (int(years[-1]) if len(years) > 0 else 0)

        df = 2 * (self.l - 1)
        crit = _interpolate_crit(_T_CRIT[self.alpha], df) if df > 0 else float("inf")

        null = TestResult(
            test_name=self.name,
            is_significant=False,
            break_year=seg_start,
            test_statistic=0.0,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
        )

        if n < max(_MIN_YEARS, 2 * self.l):
            return null

        q_vals = [r[0] for r in rows]
        y_vals = [r[1] for r in rows]

        # σ² via mean-square successive differences — robust to the breaks we detect
        mssd = sum((q_vals[i + 1] - q_vals[i]) ** 2 for i in range(n - 1)) / (2 * (n - 1))
        if mssd < _NEAR_ZERO:
            return null
        sigma = math.sqrt(mssd)

        # Minimum detectable mean difference at this significance level
        delta = crit * sigma * math.sqrt(2.0 / self.l)

        # Sequential detection ─────────────────────────────────────────────────
        # Track the best (highest t-statistic) confirmed break.
        # After a confirmed shift at index j, the next eligible check is j+l
        # (minimum regime-length constraint).
        best_break_idx: int | None = None
        best_t: float = 0.0

        mu = sum(q_vals[: self.l]) / self.l  # regime mean, initialised over first l values
        regime_start = 0
        next_check = self.l  # first index eligible for a shift test

        for j in range(self.l, n):
            if j >= next_check and j + self.l <= n and abs(q_vals[j] - mu) >= delta:
                direction = 1 if q_vals[j] > mu else -1
                boundary = mu + direction * delta

                # Confirm via RSI: must stay on the same side for l consecutive years
                rsi = 0.0
                confirmed = True
                for k in range(j, j + self.l):
                    rsi += (q_vals[k] - boundary) / (sigma * self.l)
                    if direction * rsi < 0:
                        confirmed = False
                        break

                if confirmed:
                    t_stat = abs(q_vals[j] - mu) / (sigma * math.sqrt(2.0 / self.l))
                    if t_stat > best_t:
                        best_t = t_stat
                        best_break_idx = j
                    # Start new regime: reset mean to single-point estimate and grow it
                    mu = q_vals[j]
                    regime_start = j
                    next_check = j + self.l
                    continue

            # Welford incremental update of the current regime mean
            count = j - regime_start + 1
            mu += (q_vals[j] - mu) / count

        if best_break_idx is None:
            return null

        return TestResult(
            test_name=self.name,
            is_significant=best_t > crit,
            break_year=y_vals[best_break_idx],
            test_statistic=best_t,
            critical_value=crit,
            n_years=n,
            segment_start=seg_start,
            segment_end=seg_end,
            years_tested=y_vals,
        )
