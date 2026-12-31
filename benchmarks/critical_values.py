# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "polars>=1.41.2,<2"]
# ///
"""Check the critical values of the homogeneity tests by Monte Carlo simulation.

Prints the share of homogeneous series (independent Gaussian noise) that each
test flags as significant (min_years_from_end=0), which should be close to
alpha, and the share still accepted with the default edge guard.  Run with::

    uv run --with-editable . benchmarks/critical_values.py

The statistics are re-implemented with numpy so that many series can be
simulated; the critical values are the ones rucola returns.  STARS has no
series-wide critical value, so StarsTest itself is run.  Pettitt is not covered.
Seeded, takes about 15 seconds.
"""

from __future__ import annotations

import numpy as np  # ty: ignore[unresolved-import]
import polars as pl

from rucola import BuishandTest, EasterlingPetersonTest, SNHTTest, StarsTest, WorsleyTest

SEED = 20261231
LENGTHS = (20, 30, 50, 100, 150)
ALPHAS = (0.10, 0.05, 0.01)
SERIES = 200_000
BATCH = 20_000
STARS_SERIES = 10_000
GUARD = 5  # default min_years_from_end


def max_correlations(noise: np.ndarray, *, trend: bool) -> np.ndarray:
    """|r_k| between each (mean- or trend-adjusted) series and each step, shape (series, n - 1)."""
    n = noise.shape[1]
    t = np.arange(n, dtype=float)
    basis, _ = np.linalg.qr(np.column_stack([np.ones(n), t] if trend else [np.ones(n)]))
    steps = np.array([(t >= k).astype(float) for k in range(1, n)])
    steps -= (steps @ basis) @ basis.T
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    residuals = noise - (noise @ basis) @ basis.T
    residuals /= np.linalg.norm(residuals, axis=1, keepdims=True)
    return np.abs(residuals @ steps.T)


def passes_guard(split: np.ndarray, n: int, guard: int) -> np.ndarray:
    """Mirror of the edge guard in is_inhomogeneous for a break starting at year split + 1."""
    return (split + 1 >= guard) & (n - split - 1 >= guard)


def rates(n: int, rng: np.random.Generator) -> dict[tuple[str, float, int], float]:
    """False-positive rate keyed by (test, alpha, min_years_from_end)."""
    q = pl.Series("q", rng.standard_normal(n))
    years = pl.Series("year", np.arange(n))
    classes = {"snht": SNHTTest, "buishand": BuishandTest, "worsley": WorsleyTest, "ep": EasterlingPetersonTest}
    crit = {(name, a): cls(alpha=a).detect(q, years).critical_value for name, cls in classes.items() for a in ALPHAS}
    hits = dict.fromkeys([(name, a, g) for name in classes for a in ALPHAS for g in (0, GUARD)], 0)
    for _ in range(SERIES // BATCH):
        noise = rng.standard_normal((BATCH, n))
        mean_shift = max_correlations(noise, trend=False)
        trend_shift = max_correlations(noise, trend=True)
        r_mean = mean_shift.max(axis=1)
        r_trend = trend_shift.max(axis=1)
        cumulative = np.cumsum(noise - noise.mean(axis=1, keepdims=True), axis=1)
        buishand = (cumulative.max(axis=1) - cumulative.min(axis=1)) / (np.sqrt(n) * noise.std(axis=1))
        # per test: statistic and the split at which the test places the break
        results = {
            "snht": (n * r_mean**2, mean_shift.argmax(axis=1)),
            "buishand": (buishand, np.abs(cumulative).argmax(axis=1)),
            "worsley": (r_mean * np.sqrt((n - 2) / (1 - r_mean**2)), mean_shift.argmax(axis=1)),
            "ep": (r_trend * np.sqrt((n - 3) / (1 - r_trend**2)), trend_shift.argmax(axis=1)),
        }
        for name, (values, split) in results.items():
            for guard in (0, GUARD):
                accepted = passes_guard(split, n, guard) if guard else True
                for a in ALPHAS:
                    hits[name, a, guard] += int(((values > crit[name, a]) & accepted).sum())
    result = {key: count / SERIES for key, count in hits.items()}

    for a in ALPHAS:
        for guard in (0, GUARD):
            test = StarsTest(alpha=a, min_years_from_end=guard)
            stars_rng = np.random.default_rng([SEED, n])  # same series for every setting
            detected = (test.detect(pl.Series("q", stars_rng.standard_normal(n)), years) for _ in range(STARS_SERIES))
            # guard 0: significant at all; otherwise accepted by is_inhomogeneous
            flagged = sum(test.is_inhomogeneous(r) if guard else r.is_significant for r in detected)
            result["stars", a, guard] = flagged / STARS_SERIES
    return result


def main() -> None:
    """Simulate and print the false-positive tables."""
    rng = np.random.default_rng(SEED)
    by_length = {n: rates(n, rng) for n in LENGTHS}
    for guard in (0, GUARD):
        print(f"\nfalse-positive rate, min_years_from_end={guard}")
        print(f"{'test':<10}{'alpha':>6}" + "".join(f"{f'n={n}':>9}" for n in LENGTHS))
        for name in ("snht", "buishand", "worsley", "ep", "stars"):
            for a in ALPHAS:
                print(f"{name:<10}{a:>6}" + "".join(f"{by_length[n][name, a, guard]:>9.3f}" for n in LENGTHS))


if __name__ == "__main__":
    main()
