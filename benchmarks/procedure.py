"""Benchmark the six-step procedure on simulated networks with known breaks.

Prints, for each test and consensus rule, how many of the breaks are found, how
many corrections are false and how far the corrected series are from the true
ones.  See :mod:`benchmarks.synthetic` for the data and :mod:`benchmarks.scoring`
for the measures.  Run from the repository root with::

    uv run python -m benchmarks.procedure

Seeded; the default of 60 networks per setting takes under a minute with 4
processes.  ``--networks 200`` gives steadier numbers.

``--final-check`` compares SNHT with and without ``RunConfig(final_check=True)``
instead; ``--stations 5`` does either with smaller networks.  The figures in the
algorithm guide are from::

    uv run python -m benchmarks.procedure --final-check --networks 600
    uv run python -m benchmarks.procedure --final-check --networks 600 --stations 5
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import rucola
from benchmarks.scoring import WINDOW, Score, evaluate
from benchmarks.synthetic import CLIMATES, Mode, NetworkConfig, make_network

SEED = 20261231
MODES: tuple[Mode, ...] = ("difference", "ratio")
SCENARIOS = {
    "complete": NetworkConfig(),
    "realistic": NetworkConfig(trend=True, gaps=True),
    "no-breaks": NetworkConfig(share_broken=0),
}
TESTS = {
    "snht": rucola.SNHTTest,
    "buishand": rucola.BuishandTest,
    "pettitt": rucola.PettittTest,
    "worsley": rucola.WorsleyTest,
    "ep": rucola.EasterlingPetersonTest,
    "stars": rucola.StarsTest,
}
CONSENSUS = ("any", "majority", "unanimous")


def evaluate_network(index: int, mode: Mode, scenario: str, stations: int, *, final_check: bool) -> dict[str, Score]:
    """Score every test and consensus rule, or the final check, on one network."""
    network = make_network(f"{SEED}/{scenario}/{index}", mode, replace(SCENARIOS[scenario], n_stations=stations))
    default = {"": rucola.NormalizationConfig()}
    if final_check:
        return {
            name: evaluate(network, rucola.RunConfig(mode=mode, final_check=check), default)[""]
            for name, check in (("snht", False), ("snht, final check", True))
        }
    scores = {
        name: evaluate(network, rucola.RunConfig(mode=mode, tests=[test()]), default)[""]
        for name, test in TESTS.items()
    }
    for consensus in CONSENSUS:
        config = rucola.RunConfig(mode=mode, tests=[test() for test in TESTS.values()], run_consensus=consensus)
        # The default tiebreak, "strongest_signal", accepts a break that one test passes, so the
        # consensus of the normalization only matters with tiebreak="skip"
        normalizations: dict[str, rucola.NormalizationConfig] = {
            f"all6 {consensus}": rucola.NormalizationConfig(),
            f"all6 {consensus}, skip": rucola.NormalizationConfig(consensus=consensus, tiebreak="skip"),
        }
        scores |= evaluate(network, config, normalizations)
    return scores


def print_table(scores: dict[str, Score], mode: Mode) -> None:
    """Print one table of detection and error measures."""
    unit = "degC" if mode == "difference" else "% of the station mean"
    first = next(iter(scores.values()))
    if not first.breaks:
        print(f"{first.free} break-free stations; errors in {unit}")
        print(f"{'rule':<24}{'free alarm':>12}{'free RMSE':>11}")
        for name, s in scores.items():
            print(f"{name:<24}{s.false_alarm_rate:>12.0%}{s.rmse_free:>11.3f}")
        return
    print(f"{first.breaks} breaks in {first.broken} stations, {first.free} break-free stations; errors in {unit}")
    print(
        f"{'':<24}{'hits':>6}{'exact':>7}{'yr err':>7} |{'free':>6}{'false/':>8} |"
        f"{'RMSE broken':>14}{'centred':>14}{'worse':>7}{'free':>7}"
    )
    print(
        f"{'rule':<24}{'':>6}{'':>7}{'':>7} |{'alarm':>6}{'broken':>8} |"
        f"{'raw -> corr.':>14}{'raw -> corr.':>14}{'':>7}{'RMSE':>7}"
    )
    for name, s in scores.items():
        print(
            f"{name:<24}{s.hit_rate:>6.0%}{s.exact_share:>7.0%}{s.year_error:>7.1f} |"
            f"{s.false_alarm_rate:>6.0%}{s.false_per_broken:>8.2f} |"
            f"{s.rmse_raw:>7.3f} ->{s.rmse:>5.3f}{s.centred_rmse_raw:>6.3f} ->{s.centred_rmse:>5.3f}"
            f"{s.worse_share:>7.0%}{s.rmse_free:>7.3f}"
        )


def main() -> None:
    """Simulate and print the tables."""
    parser = argparse.ArgumentParser(description="Benchmark rucola on simulated networks with known breaks.")
    parser.add_argument("--networks", type=int, default=60, help="networks per mode and scenario (default: 60)")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="processes (default: 4)")
    parser.add_argument("--mode", choices=MODES, action="append", help="only this mode (repeatable)")
    parser.add_argument("--scenario", choices=list(SCENARIOS), action="append", help="only this scenario (repeatable)")
    parser.add_argument("--stations", type=int, default=NetworkConfig().n_stations, help="per network (default: 10)")
    parser.add_argument("--final-check", action="store_true", help="only SNHT, with and without the final check")
    args = parser.parse_args()

    print(
        f"Hits: true breaks with a correction within +-{WINDOW} years.  exact: hits in the right year.\n"
        "yr err: mean distance of the corrections in broken stations to the nearest break.\n"
        "free alarm: break-free stations that were corrected.  false/broken: false corrections per broken station.\n"
        "RMSE: against the true series at the level of its last segment, no offset removed;\n"
        "centred: after removing each series' mean error.  worse: broken series further from the truth than before.\n"
        "free RMSE: error that corrections added to break-free series.\n"
        "A single test name: only that test.  all6 any/majority/unanimous: all six tests with this run_consensus,\n"
        "normalized with the defaults; 'skip': with the same consensus and tiebreak='skip'."
    )
    # One thread per process: the frames are tiny, and --jobs sets how many cores are used
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=context) as pool:
        for scenario in args.scenario or SCENARIOS:
            for mode in args.mode or MODES:
                evaluate_one = partial(
                    evaluate_network,
                    mode=mode,
                    scenario=scenario,
                    stations=args.stations,
                    final_check=args.final_check,
                )
                results = pool.map(evaluate_one, range(args.networks))
                totals: dict[str, Score] = {}
                for scores in results:
                    for name, s in scores.items():
                        totals[name] = totals.get(name, Score()) + s
                config = SCENARIOS[scenario]
                shifts = f"{CLIMATES[mode].shift} {'(log ratio)' if mode == 'ratio' else 'degC'}"
                print(
                    f"\n== {mode}, {scenario}: {args.networks} networks of {args.stations} stations, "
                    f"{config.n_years} years" + (f", shifts {shifts}" if config.share_broken else "")
                )
                print_table(totals, mode)


if __name__ == "__main__":
    main()
