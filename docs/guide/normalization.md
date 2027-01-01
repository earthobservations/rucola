# Normalization

`run()` performs the six-step detection procedure and returns a `DetectionResult` — the raw evidence of every breakpoint found, uncorrected. `normalize()` is a separate, configurable step that decides which of those detections to turn into actual corrections.

This separation means you can re-run normalization with different settings without re-running the (expensive) detection phase.

```python
detection = r.run(RunConfig(mode="ratio"))

# default normalization
result = detection.normalize()

# stricter normalization on the same detection
result = detection.normalize(NormalizationConfig(consensus="majority"))
```

---

## How normalization works

Normalization starts from the breaks that `run()` corrected: it can reject them, but it cannot add a break that `run()` did not apply (use [`RunConfig.run_consensus`](../api/normalization.md) for a more or less sensitive detection). With the default configuration it returns the same corrections, values and labels as `run()`, provided the tests use the default `min_years_from_end` and `min_relative_signal`.

For each station and each such step, normalization runs a pipeline of filters. A break is applied only when it passes **all** of them in order:

1. **Edge-effect guard** — individual test results with a break year within `min_years_from_end` of either series boundary are excluded. Breaks near the endpoints cannot be estimated reliably (Hawkins 1977) and are statistical artefacts of the test window.
2. **Signal-strength filter** — test results below `min_relative_signal` (ratio of test statistic to critical value) are excluded at the same stage, even if technically significant. The default of 1.0 matches the binary significance threshold; raise it to demand stronger evidence.
3. **Consensus** — how many of the remaining (edge-safe, strong-enough) significant tests must agree that the break is real.
4. **Year agreement** — significant tests must agree on the break year within `break_window_years` (±years).
5. **Tiebreak** — when consensus or year agreement fails, optionally accept the break if at least one test passes.
6. **Magnitude filter** — `min_correction_magnitude` discards trivially small corrections (`|factor − 1|` in ratio mode, `|factor|` in difference mode).
7. **Predicate** — an optional `BreakPredicate` expression that can inspect all break properties and return `True` (accept) or `False` (discard).

With [`RunConfig(final_check=True)`](algorithm.md#final-check), `run()` has already dropped the breaks it did not confirm, so normalization cannot apply them.

A break keeps the year `run()` used as long as a passing test puts it there. Only if the filters leave no such test (for example a stricter `min_years_from_end`) does it move to the year of the passing test with the highest signal.

### Factors build on each other

`run()` estimates each factor on the series with the earlier corrections. So if you reject one, or a break moves, the later factors of that station are estimated again, against the same reference series, from the Q-series stored with each detection. The reference series themselves are not rebuilt, neither for this station nor for stations that used it as a reference.

After the [final check](algorithm.md#final-check) each factor is relative to the series with *all* other corrections of the station, so rejecting one re-estimates the others, earlier or later.

Results saved by rucola 0.1.0 have no stored Q-series. They normalize as before as long as nothing earlier is rejected; otherwise the factor from `run()` is used and a warning is issued, and a break is rejected rather than moved.

### Cap

By default all breaks that pass are applied. With `max_corrections_per_station` set, those with the strongest evidence are kept (smallest [p-value](#p-values), then highest relative signal) and their factors are estimated without the others.

### Group labels

A label describes the series that was tested. If the corrections differ from those of `run()`:

| Applied corrections | Label |
|---|---|
| some detected breaks left out, one applied | `IC4` or `IC5` |
| some detected breaks left out, two or more applied (only results saved by 0.1.0) | `IC4`, `IC5` or `ICC6` |
| all detected breaks left out | `I4` |
| `overrides` that differ from `run()` | `UNVERIFIED` (never tested) |
| a break moved to a year `run()` did not use | `UNVERIFIED` |

`UNTESTABLE` and `INSUFFICIENT_DATA` stay unless overrides change the series. The detection result keeps the label of `run()`.

---

## Edge-effect guard

The `min_years_from_end` parameter (default: **5**) discards test results whose break year falls within that many years of the start or end of the test segment. Breakpoints detected near the boundaries of a series cannot be estimated reliably — the test window is too short on one side to distinguish a true break from random variation. This is the edge-effect artefact described by Hawkins (1977).

The boundaries are those of the segment in the test result. Where `run()` had to leave out [outlying values near an end](algorithm.md#outlying-values-near-an-end) to find a break, that segment is shorter than the series, and a factor that is estimated again leaves those values out too. With several tests, what any significant test left out stays out, also if it puts the break in another year.

```python
NormalizationConfig(min_years_from_end=5)   # default — matches HomogenizationTest default
NormalizationConfig(min_years_from_end=10)  # stricter: wider exclusion zone
NormalizationConfig(min_years_from_end=0)   # disable the guard (not recommended)
```

The default of 5 matches the `min_years_from_end` used by all six bundled tests during the detection phase. If you configure a different `min_years_from_end` on your tests, set the same value here so detection and normalization use a consistent rule.

---

## Signal-strength filter

`min_relative_signal` (default: **1.0**) discards individual test results whose ratio of test statistic to critical value falls below the threshold, even when the binary significance flag is set. The default of 1.0 is equivalent to requiring significance at the configured `alpha` level. Raising it demands a more convincing signal.

```python
NormalizationConfig(min_relative_signal=1.0)   # default — accept any significant result
NormalizationConfig(min_relative_signal=1.5)   # require signal 1.5× the critical value
NormalizationConfig(min_relative_signal=2.0)   # very conservative
```

This filter is applied at the same stage as the edge-effect guard, before consensus is counted. It mirrors the `min_relative_signal` parameter on each `HomogenizationTest`; if you raise it during detection, raise it here too for consistent behaviour.

---

## Consensus modes

| `consensus` | Break is accepted when… |
|---|---|
| `"any"` | at least 1 test is significant |
| `"majority"` | more than half of the tests are significant (default) |
| `"unanimous"` | all tests are significant |
| `"strongest_signal"` | the test with the highest relative signal passes, whatever the others say |

When consensus is not met, or the passing tests disagree on the year, `tiebreak` controls what happens:

- `"strongest_signal"` (default) — apply the break if at least one test passes
- `"skip"` — discard the break entirely

So with the default tiebreak, `"any"`, `"majority"` and `"unanimous"` give **identical results**: one passing test is enough. The three differ only with `tiebreak="skip"`:

```python
NormalizationConfig(consensus="unanimous", tiebreak="skip")   # very conservative
NormalizationConfig(consensus="any", tiebreak="skip")         # only the years must agree
```

### p-values

`relative_signal` (statistic / critical value) is not comparable between tests: for the same break SNHT's is typically much larger than Buishand's. [`p_value(test_result)`](../api/tests.md) gives the approximate probability of such a signal in a homogeneous series, for every built-in test except STARS (and not for your own tests).

Pettitt's p-value is conservative: in homogeneous series of 20 to 100 years about 3 % have `p <= 0.05`.

Comparable does not mean better at locating a break. By default `run()` still takes the break year from the test with the highest relative signal, which in practice favors SNHT. `RunConfig(rank_by="p_value")` takes the one with the smallest p-value instead, and in simulations this was **clearly less accurate** when Pettitt was combined with SNHT or Worsley. With SNHT, Buishand and Pettitt, 100 years and a shift of one standard deviation:

| `rank_by` | exact year | within 2 years | mean error |
|---|---|---|---|
| `"relative_signal"` | 27 % | 60 % | 4.8 years |
| `"p_value"` | 22 % | 50 % | 9.3 years |

It made little difference for SNHT with Buishand or Easterling–Peterson. It helped only for Buishand with Pettitt, without SNHT or Worsley; those two tests together still located breaks much less accurately than any set with SNHT.

`RunConfig(break_window_years=2)` additionally requires the tests counted for `run_consensus` to agree on the year. It is off by default, because a station with two breaks, where the tests each find a different one, then counts as homogeneous.

---

## Break predicates

A `BreakPredicate` is a callable object that receives a [`BreakInfo`][rucola.BreakInfo] and returns `True` to accept the break or `False` to discard it. Predicates are composable and fully serializable.

### Available predicates

| Predicate | Accepts a break when… |
|---|---|
| `YearBetween(min=, max=)` | break year is within `[min, max]` (both bounds optional, inclusive) |
| `StationIn(station_ids)` | station ID is in the whitelist |
| `StepIn(steps)` | break was detected at one of the given procedure steps (2, 4, 61, 62) |
| `MagnitudeAbove(threshold)` | correction magnitude is strictly greater than the threshold |
| `TestSignificant(test_name)` | the named test flagged the series as significant |
| `SignalAbove(threshold)` | maximum relative signal across all tests is strictly greater than the threshold |
| `NSignificantAbove(n)` | at least `n` tests are significant (absolute count) |
| `NeighborCountAbove(n)` | at least `n` reference stations were used to build the reference series |

Note that the `*Above` predicates differ at the boundary: `MagnitudeAbove` and `SignalAbove` are strict (`>`), while `NSignificantAbove` and `NeighborCountAbove` mean "at least `n`" (`>=`).

With [`target_neighbors_per_year`](algorithm.md#years-with-few-neighbors) above 0,
`NeighborCountAbove` counts the added reference stations too, also those that
cover only a few years, so it says less about how many have data in any one year.

`StepIn` matches the internal step number of a detection. Step 6 runs two passes, recorded as `61` (6a) and `62` (6b), so `StepIn({6})` matches nothing; use `StepIn({61, 62})`. Step 3 only classifies and records no detections, and steps 1 and 5 record breaks without correcting the series, so `StepIn({1, 3, 5})` matches nothing. Step 4 also records, without applying it, the further break of an `IC4` station, and step 6 keeps its passes on record when it does not apply them.

```python
from rucola import (
    YearBetween, StationIn, StepIn,
    MagnitudeAbove, TestSignificant,
    SignalAbove, NSignificantAbove, NeighborCountAbove,
)

YearBetween(min=1960)              # no upper bound
YearBetween(max=2010)              # no lower bound
YearBetween(min=1960, max=2010)    # both bounds

StationIn({"S1", "S3", "S7"})     # frozenset or set

StepIn({2, 4})                     # only the single-break corrections of steps 2 and 4

MagnitudeAbove(threshold=0.05)     # ratio: |factor − 1| > 0.05
                                   # difference: |factor| > 0.05

TestSignificant("snht")            # only if the SNHT was significant
TestSignificant("buishand")

SignalAbove(threshold=1.5)         # signal must be above 1.5× the critical value
                                   # (stricter than the binary 95 % threshold)

NSignificantAbove(n=2)             # at least 2 tests must be significant
                                   # regardless of how many tests were run

NeighborCountAbove(n=4)            # require a solid reference pool
```

### Combining predicates

Use `&`, `|`, and `~` to compose predicates into arbitrary expressions:

```python
# AND — both conditions must pass
p = YearBetween(min=1960, max=2010) & MagnitudeAbove(threshold=0.05)

# OR — either condition suffices
p = YearBetween(max=1970) | YearBetween(min=2000)

# NOT — invert
p = ~StationIn({"S_manual"})

# freely nested
p = (MagnitudeAbove(threshold=0.05) & NSignificantAbove(2)) | StationIn({"S_priority"})
```

### Predicate and consensus together

The predicate runs **after** consensus. This means consensus first decides whether there is enough evidence for a break, and the predicate then decides whether that break should be applied given additional context.

```python
# Require majority agreement, but still restrict to a trusted year range
NormalizationConfig(
    consensus="majority",
    predicate=YearBetween(min=1960, max=2010),
)
```

### Predicate and min_correction_magnitude together

`min_correction_magnitude` and the predicate are independent filters — both must pass. Either can be used alone or together:

```python
# magnitude filter + predicate
NormalizationConfig(
    min_correction_magnitude=0.02,
    predicate=YearBetween(min=1960),
)
```

Use `MagnitudeAbove` as a predicate when you want to combine the magnitude condition with other predicate logic:

```python
# magnitude check as part of a composed predicate
NormalizationConfig(
    predicate=MagnitudeAbove(threshold=0.05) & NeighborCountAbove(4)
)
```

### Overrides and predicates

`overrides` bypass the predicate entirely. When a station is listed in `overrides`, no consensus check, predicate, magnitude filter or cap is applied to its corrections.

```python
NormalizationConfig(
    predicate=YearBetween(min=1970),
    overrides={
        "S_special": [(1955, 1.08)],   # applied regardless of YearBetween
    },
)
```

---

## Serialization

All built-in predicates and compositions are serializable:

```python
from rucola import BreakPredicate, YearBetween, StationIn

p = YearBetween(min=1960) & ~StationIn({"S_bad"})

# round-trip
d = p.to_dict()
p2 = BreakPredicate.from_dict(d)
```

`RunConfig` and `NormalizationConfig` have `to_dict()` / `from_dict()` too, and the results store them:

```python
result = detection.normalize(config)
result.run_config            # dict of the RunConfig, without progress and on_step
result.normalization_config  # dict of the NormalizationConfig
result.run_rucola_version, result.rucola_version

config = NormalizationConfig.from_dict(result.normalization_config)
```

Only built-in tests and predicates can be rebuilt from such a dict; custom ones are recorded by name (a custom test makes `RunConfig.from_dict` raise). The input data is not stored. Saved files carry a format number, and loading an unknown one raises a `ValueError`.

---

## Manual overrides

Override the algorithmic detections for specific stations by providing exact `(break_year, factor)` pairs. This is useful when you have external metadata confirming a break that the algorithm missed or placed incorrectly.

```python
NormalizationConfig(
    overrides={
        "S1": [(1978, 1.12)],             # one manual correction
        "S2": [(1965, 0.95), (1990, 1.07)],  # two corrections
    }
)
```

Overrides replace all algorithmic detections for the named station. Other stations are unaffected. Every override is applied, however many there are, and each is recorded with `step=0`. A station ID that is not in the result raises a warning.
