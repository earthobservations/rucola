# Algorithm

rucola implements the six-step quality control and homogenization procedure
described in [González-Rouco et al. (2001)](https://doi.org/10.1175/1520-0442(2001)014<0964:QCAHOP>2.0.CO;2),
with six pluggable breakpoint tests (SNHT, Buishand, Pettitt, Worsley, Easterling–Peterson, STARS)
and an iteratively refined reference station pool.

## Problem statement

Long climate records from ground stations are regularly affected by
*non-climatic discontinuities* — abrupt shifts in the measured values caused by:

- station relocations
- instrument replacements or recalibrations
- changes in observation practice or time of observation
- changes in the immediate environment of the station (urbanisation, vegetation)

These shifts are indistinguishable from genuine climate signals in a single
station's record, but can be detected by comparing the station against a set of
nearby *reference stations* that share the same large-scale climate signal but
were not affected by the same change.

## The Q-series

The core input to every statistical test is the **Q-series** — a normalized
anomaly series that isolates the candidate station's behaviour relative to its
reference stations.

**Ratio mode** (multiplicative, for precipitation):

$$Q_t = \frac{P_t^{(i)} / \bar{P}^{(i)}}{G_t}$$

where $P_t^{(i)}$ is the candidate value, $\bar{P}^{(i)}$ is the candidate's
own mean, and $G_t$ is the correlation-weighted mean of reference stations,
each likewise normalized by their long-term mean (over the reference stations
that have a value in year $t$):

$$G_t = \frac{\sum_j r_j^2 \cdot P_t^{(j)} / \bar{P}^{(j)}}{\sum_j r_j^2}$$

**Difference mode** (additive, for temperature):

$$Q_t = T_t^{(i)} - G_t, \quad
G_t = L + \frac{\sum_j r_j^2 \cdot (T_t^{(j)} - \bar{T}^{(j)})}{\sum_j r_j^2}, \quad
L = \frac{\sum_{\text{all } j} r_j^2 \cdot \bar{T}^{(j)}}{\sum_{\text{all } j} r_j^2}$$

where $\bar{T}^{(j)}$ is the mean of reference station $j$ and $L$ is a constant,
so that a warm or cold station does not shift the reference in the years it
has data. If all reference stations cover the same years, $G_t$ is simply the
weighted mean of their values.

In both cases weights are $r_j^2$ — the squared Pearson correlation between
the candidate and each reference station over the overlapping record.

### Reference stations with records of different length

A mean over 1950–1980 and one over 1990–2020 are not comparable: with a trend in
the climate, normalizing each station by its own mean would leave a step in the
reference wherever a station starts, ends or has a gap. So if the reference
stations cover different years, their means $\bar{T}^{(j)}$ or $\bar{P}^{(j)}$
are first adjusted: they are chosen together such that, over its own years, each
station's anomaly averages the same as the reference's (difference mode:
$\sum_{t \in j} (a_t^{(j)} - A_t) = 0$; ratio mode:
$\sum_{t \in j} a_t^{(j)} = \sum_{t \in j} A_t$, where $a^{(j)}$ is the
station's anomaly and $A$ their weighted mean in year $t$). This is a small
linear system. No year common to all stations is needed, only records that
overlap in a chain. Groups of stations without any year in common cannot be
compared, and a step between them can remain.

**Limit: short overlaps.** The levels are estimated from the years the records
share. With few such years they are poorly determined, and their noise becomes a
step in the reference, which can then be detected as a break in a homogeneous
station. In simulations where two reference stations end and three others start
around the same time, this happened in about half of the cases with 1 shared
year, a quarter to a third with 3, about 10 % with 10 and about 5 % with 20.
Without a trend in the climate this can be worse than normalizing each station
by its own mean (or, in difference mode, than averaging raw values from stations
with similar mean levels). In ratio mode it can therefore be worse than in
rucola 0.1.0. Neither `min_overlap_years` nor `min_neighbors` guards against
this: both compare a reference station with the candidate, not with the other
reference stations.

The adjustment also assumes that the stations share one climate signal. A station
with a trend of its own still leaves small steps where it starts or ends.

## Reference station selection

For each candidate station, up to `max_neighbors` reference stations (more with
[`target_neighbors_per_year`](#years-with-few-neighbors)) are selected from the
pool of available stations based on:

1. **Pearson correlation** — only stations with correlation ≥ `min_correlation`
   (default 0.5) over at least `min_overlap_years` (default 10) overlapping
   years are considered
2. **Distance** (optional) — if `max_distance_km` is set, stations beyond that
   radius are excluded before correlation is computed
3. **Group membership** — each step restricts the pool to certain groups: step 1
   uses all stations, steps 2 and 3 use homogeneous and corrected inhomogeneous
   stations, and steps 4 to 6 use only stations classified as homogeneous
   (including those homogeneous after correction); see
   [the six steps](#the-six-steps)

With `correlation_method="raw"` (default, the current procedure) the annual
values are correlated. A large break or a trend in either series distorts this:
a good neighbor can be rejected because the candidate has a break.
`correlation_method="first_difference"` correlates the year-to-year changes
instead (Peterson & Easterling 1994), in which a break affects only one value.
A change is only taken between consecutive calendar years, and
`min_overlap_years` then counts the changes both stations have.

A correlation is undefined if either series is constant, up to rounding, over
the shared years (or changes), so such a pair does not count. With
`first_difference` this includes a series that rises or falls by the same amount
every year.

A station is tested only if at least `min_neighbors` (default 1) stations
qualify.

### Years with few neighbors

Where records have gaps or start late, the `max_neighbors` best correlated
stations can all be missing in some years of the candidate, so that its early
years are compared with few stations or none.
`RunConfig(target_neighbors_per_year=5)` adds stations for those years. It is
**off by default (0) and not part of González-Rouco et al. (2001)**, who used
"between 5 and 10" references and filled some gaps from other stations first.

1. The `max_neighbors` best correlated stations are chosen, as without it.
2. Going on down the ranking, a station is added if it has a value in a year of
   the candidate in which fewer than `target_neighbors_per_year` chosen stations
   have one.

Added stations meet the same conditions as the others (`min_correlation`,
`min_overlap_years`, `max_distance_km` and the group of the step) and are
weighted by $r^2$ like them. Only years in which the candidate has a value count,
and where step 6 tests a part of the record, only those of the part. With
`first_difference`, too, it is the annual values that count, as the reference is
built from them. The number is a target, not a requirement: a year that cannot
reach it keeps what there is, and no station is left untested because of it.
`min_neighbors` is something else: a station with fewer qualifying neighbors in
total is not tested.

With complete records and a target of at most `max_neighbors`, the option changes
nothing; a higher target adds stations there, too. How it does with gaps was
studied with SNHT on simulated networks, with 10 neighbors and a target of 5.
Each cell gives the breaks found / break-free stations corrected / error of the
broken stations (RMSE, °C or % of the mean):

| | 10 neighbors | 20 neighbors | 10, target 5 |
|---|---|---|---|
| Temperature, 9 kinds of networks | 46 % / 25 % / 0.22 | 55 % / 23 % / 0.14 | 58 % / 23 % / 0.13 |
| Precipitation, positions and gaps of the DWD stations | 54 % / 11 % / 7.8 | 75 % / 7 % / 5.8 | 88 % / 7 % / 3.8 |
| Precipitation, poor or difficult networks | 22 % / 18 % / 6.3 | 25 % / 13 % / 5.3 | 26 % / 10 % / 5.2 |
| Temperature, with `final_check` | 31 % / 5 % / 0.29 | 45 % / 4 % / 0.19 | 53 % / 6 % / 0.14 |
| Precipitation (DWD), with `final_check` | 37 % / 4 % / 9.3 | 60 % / 3 % / 6.9 | 85 % / 2 % / 2.9 |

On the DWD data of Saxony (temperature / precipitation), where the truth is not
known:

| | 10 neighbors | 20 neighbors | 10, target 5 |
|---|---|---|---|
| Corrections | 44 / 151 | 56 / 163 | 51 / 203 |
| Corrections with `final_check` | 18 / 82 | 34 / 99 | 33 / 134 |
| Station years with at least 3 neighbors | 77 % / 77 % | 90 % / 87 % | 99 % / 100 % |
| Neighbors per station, mean (most) | 10 / 10 (10 / 10) | 20 / 20 (20 / 20) | 18 / 22 (33 / 64) |
| Stations that change when 10 % are left out | 39 % / 20 % | 33 % / 17 % | 26 % / 15 % |

Compared with 10 neighbors, 33 of 51 temperature and 145 of 311 precipitation
stations get another number of corrections or a break year that moves by more
than 2 years.

**When to use it:** many records with gaps, late starts or early ends, in a dense
network with many well correlated stations.

**When not to:**

- Few good neighbors: in simulated networks of 18 stations, 38 % instead of 21 %
  of the break-free stations were corrected, without clearly more breaks found.
  `max_neighbors=20` did the same.
- Trends that differ between regions: with `final_check`, 18 % instead of 9 % of
  the break-free stations were corrected.
- A change common to 60 % of a region: 49 % instead of 31 % of the break-free
  stations were corrected.

Runs take longer, about twice as long on the DWD precipitation data. Added
stations can share few years with the other references, which is the
[limit of short overlaps](#reference-stations-with-records-of-different-length). Several tests, other tests than
SNHT, monthly data, `first_difference`, `max_distance_km` and other regions were
not studied. The figures come from the
[study in issue #79](https://github.com/earthobservations/rucola/issues/79), not
from the benchmark of this repository, whose networks of 10 stations cannot show
the effect.

## Statistical tests

Six breakpoint tests are available, all operating on the Q-series:

| Test | Reference | Type |
|---|---|---|
| **SNHT** | Alexandersson (1986) | Likelihood ratio, single break |
| **Buishand range** | Buishand (1982) | Cumulative deviation |
| **Pettitt** | Pettitt (1979) | Non-parametric rank |
| **Worsley likelihood ratio** | Worsley (1979) | Likelihood ratio |
| **Easterling–Peterson** | Easterling & Peterson (1995) | Two-phase regression |
| **STARS** | Rodionov (2004) | Sequential regime-shift (MSSD variance) |

STARS (`StarsTest`) is distinct from the other five in that it propagates a running regime mean rather than maximising a global statistic. This makes it sensitive to gradual shifts that accumulate across the series. Configurable parameters: `l` (minimum regime length / RSI confirmation window, default 10) and the shared `alpha`, `min_years_from_end`, `min_relative_signal`.

Each test returns a break year, a test statistic, and a significance flag
based on a configurable `alpha` level. When multiple tests are used, a
**consensus rule** (`any`, `majority`, `unanimous`, or `strongest_signal`)
determines whether a break is accepted. During detection the break years of the
tests are ignored unless `RunConfig.break_window_years` is set; see
[p-values](normalization.md#p-values) for this and for how the break year is chosen.

### Critical values and false-positive rates

On a homogeneous series a test should report a break with probability `alpha`.

| Test | Critical values | Supported `alpha` |
|---|---|---|
| SNHT | Simulated values of Khaliq & Ouarda (2007), rescaled by $n/(n-1)$ because rucola standardises with divisor $n$ | 0.01, 0.05, 0.10 |
| Buishand range | Table of Buishand (1982) | 0.01, 0.05, 0.10 |
| Pettitt | Analytical approximation of Pettitt (1979) | any |
| Worsley, Easterling–Peterson | Computed from the improved Bonferroni bound of Worsley (1982) with Siegmund's discrete-time correction | any |
| STARS | Student $t$ threshold applied to each year | 0.01, 0.05, 0.10 |

The values assume independent, normally distributed Q-series values.
`benchmarks/critical_values.py` checks SNHT, Buishand, Worsley and
Easterling–Peterson for 20 to 150 years: without the edge guard the simulated
rates are within about 10 % of `alpha` (for example 0.047–0.053 at 0.05).
Breaks within `min_years_from_end` of an end are rejected afterwards, so fewer
are accepted: with the default of 5 and `alpha=0.05`, about 0.02–0.04 for SNHT,
Worsley and Easterling–Peterson, and 0.045–0.053 for Buishand.

**STARS is different.** `alpha` is the level of the threshold each year is
compared with (Rodionov 2004), not of the whole series. With `alpha=0.05` and
`l=10`, the simulated share of homogeneous series with at least one shift is
about 0.01 for 20 years, 0.11 for 50, 0.15 for 100 and 0.17 for 150.

### Outlying values near an end

A very large or small value in the last or first year or two can give the highest
peak of a test. That peak lies within `min_years_from_end` of the end and is
rejected, and a break further inside the series goes unseen. So if a break is
significant but that close to an end, with at most two values between it and the
end, `run()` repeats the test without those values (at most two per end). It uses
the new result only if that passes the significance, edge and signal checks;
`segment_start`, `segment_end` and `n_years` of the `TestResult` then refer to the
shortened series. `test.detect()` itself always tests the whole series;
`test.detect_past_edges()` does what `run()` does.

The [step size](#step-size-estimation) is estimated without the left-out values
too: from the years that every significant result covers. With several tests,
what one of them left out stays out, even if it puts the break in another year
than the one used and another tested the whole series. (A result that covers no
value on one side of the break is ignored.) The correction is still applied
to every year before the break, left-out ones included.

Simulated with SNHT alone, independent Gaussian noise, 50 years and two values raised or
lowered by 6 standard deviations in the last two years, a break of 1 standard
deviation in the middle was found within 2 years in 47 % of the series (48 %
without the outliers, 0 % without the second run). Among those, the mean absolute
error of the step was 0.24 standard deviations (0.22 without outliers, 0.48 if
they entered the estimate); with 20 years it was 0.65 (0.57 and 1.22).
Homogeneous series with such outliers were flagged in 4 % (0 % before; 3 %
without outliers).

The price is that a real shift of one or two years at an end is now looked past
too, and a break may then be reported in the rest of the series. With two values
shifted by 3 standard deviations in 50 homogeneous years, SNHT flagged 5.1 %
instead of 3.0 % (shift at one end) and 7.0 % instead of 2.5 % (at both ends).

Limits:

- Longer edge segments are never left out, because what remains of a shift there
  is often found again just outside the guard. In 50 years, a shift of 5
  standard deviations in the last four still hides a break of 1 standard
  deviation from SNHT.
- The figures are for SNHT. Worsley and Easterling–Peterson also gain.
  Buishand's range test gains much less, so outlying values can still hide a
  break from it. STARS with `l` above `min_years_from_end` (the default) never
  has a break this close to an end, so nothing changes for it.
- With several tests, a 20-year series and outliers in the first two years, a
  weak break (1 standard deviation) can still end up slightly worse than with no
  correction at all.

## The six steps

The procedure iterates through six steps, progressively refining the reference
pool and correcting detected breaks. At each step, stations are classified into
groups — **H** (homogeneous) and **I** (inhomogeneous) — which determine their
eligibility as references in subsequent steps.

| Step | Candidates | Reference pool | Groups produced |
|---|---|---|---|
| **1** | ALL | ALL | H1, I1 |
| **2** | ALL (original) | H1 + corrected I1 | H2, I2 |
| **3** | corrected I2 | H2 + corrected I2 | HC3, IC3 |
| **4** | ALL | H2 + HC3 | H4, HC4, I4, IC4 |
| **5** | I4 | H4 + HC4 | HC5, IC5 |
| **6** | IC4 + IC5 | H4 + HC4 + HC5 | HCC6, ICC6 (else IC4, IC5 stay) |

The procedure follows González-Rouco et al. (2001). The corrections of step 1
only serve the reference series of step 2: step 2 tests each original series
again. The series found inhomogeneous at step 2 (I2) or step 4 (I4) are
corrected once; step 3 and step 5 only test the corrected series. So `H4` means
no correction, `HC4` the step 2 correction and `HC5` the step 4 correction.
Reference stations are chosen with the correlations of the series as tested.

Stations with a second break (IC4, IC5) start again from the original series at
step 6: first the later of the two known breaks is estimated on the data from
the earlier one onwards (6a), then the earlier one on the full series (6b). A
final diagnostic re-test (6c) checks the doubly-corrected series against the
same reference stations: if the consensus still flags an inhomogeneity, the
station is classified `ICC6` ("still inhomogeneous after two corrections",
González-Rouco et al. 2001), otherwise `HCC6`. The 6c result is stored as a
`DetectionRecord` for inspection but is never applied as a correction.

If 6a and 6b do not give two corrections, because a pass finds nothing or cannot
be run, the step 6 result is discarded: the series keeps the correction of step 2
or 4 and the label `IC4` or `IC5`, still inhomogeneous. So the label tells how
many corrections a series carries: none for `H4`, one for `HC4`, `HC5`, `IC4`
and `IC5`, two for `HCC6` and `ICC6`.

### Where the paper is silent

These are interpretations of rucola, not statements of González-Rouco et al.
(2001):

- Step 6 starts again from the original series, so its two corrections replace
  the one of step 2 or 4.
- The "first inhomogeneity" of step 6 is the chronologically earliest of the two
  known breaks, not the one detected first.
- If step 6 does not arrive at two corrections, the earlier correction is kept
  and the station stays `IC4` or `IC5`. How often this happens depends on the
  data: in simulations it affected about 1–4 % of the stations reaching step 6
  without gaps, but about 37 % in networks with gaps and passes that could not
  be run, and in the DWD scenarios of the test suite more than half. Where the
  case was rare, its accuracy could not be told apart from keeping whatever
  step 6 found, or from forcing the known break.

### Stations that cannot be tested

A station cannot be tested at a step if fewer than `min_neighbors` stations in
the reference pool qualify, or if the Q-series has too few values for a break to
be found (fewer than twice the test's `min_years_from_end`; with several tests,
when too few of them could run to reach `run_consensus`). It is then not treated
as homogeneous: it does not join that step's homogeneous reference stations and
is labelled **UNTESTABLE**, unless a later step can test it. This also applies to
a station that was tested earlier, for example against stations that are not
homogeneous, so it can have corrections; `neighbors_by_step` shows at which
steps it was tested. At step 6, a station that cannot be tested stays `IC4` or
`IC5`.

`RunConfig(station_ids=[...])` limits which stations are reported. All stations
are still processed and serve as references, so the results are those of a full
run.

Stations with fewer non-null years than `min_series_years`, or
with a consecutive null gap exceeding `max_gap_years`, are labelled
**INSUFFICIENT_DATA** and skipped entirely.

## Final check

`RunConfig(final_check=True)` tests every correction once more after the six
steps. It is **off by default and not part of González-Rouco et al. (2001)**.

It addresses the [stations without a break that get corrected](#benchmark-on-simulated-networks)
because their neighbors have breaks: the reference series of steps 2 and 4 still
contain breaks of their own. After step 6 most of these are corrected, so a
correction can be tested against better references:

1. For each correction, take the original series with the station's *other*
   corrections applied and test it against references from the corrected series of
   all stations (not only the homogeneous ones).
2. The correction is confirmed if the tests find a break, with `run_consensus` as
   in the steps, within 2 years of it. Of a station's unconfirmed corrections the
   one with the weakest signal is dropped, and the rest are tested again.
3. The factors of the corrections that are left are estimated again, against the
   same references. As in the steps, the values that a significant test left out
   to get past [outliers near an end](#outlying-values-near-an-end) stay out.
4. All of this is repeated with the series as they are now until nothing is
   dropped. The check only drops corrections, so this ends. The factors are those
   of the last round, relative to the references as corrected before it.

A correction that cannot be tested stays as it is. The check adds no break and
moves none.

A station that loses a correction is tested once more, with what is left, and
labelled by the outcome: `H4` or `I4` without a correction, `HC4` or `IC4`
(`HC5` or `IC5` if step 5 had tested it) with one. So `I4` here means that the
check did not confirm the correction, but the series still shows a break, for
example in another year. Other stations keep their label, and the re-test of
step 6 (`63` in `detections_by_step`) still describes the series after step 6.

The dropped corrections are listed, with the factors they had, in
`StationResult.dropped_by_final_check`; in the `DetectionResult` their
`DetectionRecord.final_check` is `"dropped"`, and `to_markdown()` marks them.

`normalize()` does not run the check again. It filters the corrections that are
left, by the test results of the step that found them and by their new factors. If
it rejects one of two corrections of a station, it estimates the other without it.

### Effect

Simulated as in the [benchmark](#benchmark-on-simulated-networks), SNHT, 600
networks per row (about 3,900 breaks with 10 stations, 2,000 with 5), without →
with the check:

| Networks of 10 stations | Breaks found | Break-free stations corrected | RMSE of broken series |
|---|---|---|---|
| difference, complete | 92 → 92 % | 21 → 8 % | 0.081 → 0.070 °C |
| difference, with gaps | 90 → 89 % | 22 → 8 % | 0.095 → 0.082 °C |
| ratio, complete | 91 → 91 % | 19 → 7 % | 2.27 → 2.03 % of the mean |
| ratio, with gaps | 89 → 88 % | 20 → 8 % | 2.49 → 2.25 % of the mean |

| Networks of 5 stations | Breaks found | Break-free stations corrected | RMSE of broken series |
|---|---|---|---|
| difference, complete | 87 → 85 % | 29 → 16 % | 0.128 → 0.112 °C |
| difference, with gaps | 82 → 80 % | 31 → 17 % | 0.147 → 0.137 °C |
| ratio, complete | 84 → 83 % | 30 → 20 % | 3.57 → 3.23 % of the mean |
| ratio, with gaps | 80 → 78 % | 27 → 16 % | 3.96 → 3.65 % of the mean |

In networks without any break, 3–4 % of the stations are corrected with or
without the check.

```bash
uv run python -m benchmarks.procedure --final-check --networks 600
uv run python -m benchmarks.procedure --final-check --networks 600 --stations 5
```

### Caveats

- **It drops much of what is corrected in real data.** On the DWD annual data of
  Saxony used in the test suite (December 2026), 44 temperature corrections become
  18 (59 % fewer) and 151 precipitation corrections become 82 (46 % fewer).
  Without a known truth there is no telling how many of the dropped ones were
  real. 15 temperature and 33 precipitation stations are left uncorrected but
  labelled `I4`.
- Small networks gain less and lose more true breaks, see the second table.
- Not measured: more than two breaks per station, century-long records, noise
  that depends on the previous year, gradual changes, and other tests than SNHT.
- `run()` takes longer: about 1.5 to 1.8 times as long on the DWD data.

## Stability of the breaks

**A single break year is often uncertain.** The result depends on which stations
are in the network: a station's neighbors decide its reference series, and
changes spread through the corrections and groups of other stations. On the DWD
annual data of Saxony used in the test suite (SNHT, defaults, January 2027),
where "changed" means another number of breaks or a break year moved by more
than 2 years:

| DWD annual data | Temperature | Precipitation |
|---|---|---|
| Stations that change when 10 % of the stations are left out | 44 % | 25 % |
| Breaks of the full run not found again | 35 % | 37 % |
| Stations that change when a single station is left out, on average | 13 of 51 | 7 of 311 |

When a single station is left out, more than half of the changes are at stations
that never used it as a neighbor. Breaks whose test statistic is barely above the critical value
are the least stable.

### How to check

`Rucola.stability()` repeats the run on random subsets of the stations and
reports for each correction of `run()` the share of subsets in which it returns:

```python
import rucola

data = rucola.Rucola.from_csv("values.csv", "stations.csv")
config = rucola.RunConfig(mode="difference")
stability = data.stability(config)  # 21 runs: all stations and 20 subsets
print(stability.sort("share"))  # station_id, break_year, factor, share, n_subsets
```

- Each subset leaves out 10 % of the stations (`drop`), at least one.
- A station is only counted in the subsets that contain it; `n_subsets` says how
  many these are. Where the station cannot be tested, its breaks do not return.
- A break returns if the station has a correction within 2 years of it
  (`window`). The size of the correction is not compared, and of two close breaks
  each needs its own correction.
- Only the breaks of the run on all stations are listed, not those that appear
  only in subsets.
- The run takes about `n_subsets + 1` times as long as `run()`.

### How to read the share

A low share says that the break depends on a few stations being there. Share of
corrections that are real in simulated networks with the positions and gaps of
the DWD stations, with simple breaks or a difficult mix (many small breaks,
gradual changes, dependence from year to year, uneven noise):

| Returns in | < 25 % | 25–50 % | 50–75 % | 75–90 % | ≥ 90 % |
|---|---|---|---|---|---|
| Temperature, simple breaks | 2 % | 11 % | 32 % | 54 % | 97 % |
| Temperature, difficult mix | 31 % | 52 % | 67 % | 78 % | 93 % |
| Precipitation, simple breaks | 11 % | 35 % | 53 % | 75 % | 94 % |
| Precipitation, difficult mix | 34 % | 35 % | 49 % | 62 % | 78 % |

The share separates real from false corrections better than the strength of the
test signal, but **a high share is no proof**. A false correction caused by a
neighbor's break can be stable too: leaving out 10 % of the stations keeps most
neighbors, and with them what is wrong with them. In small networks this is
common: with 10 stations (simulated, difference mode), false corrections returned
in 70 % of the subsets on average, and of the corrections that returned in 75 to
90 % only about a third were real. The shares in real data need not mean the same as in these
simulations.

With 20 subsets the share is itself rough. On the DWD data, its standard
deviation between seeds is 0.08 (temperature) and 0.09 (precipitation) on
average, and about 0.11 for breaks that return in a quarter to three quarters of
the subsets. Between two seeds, one break in ten differs by more than 0.22 to
0.24. Use `n_subsets=100`, which takes about five times as long, before acting on
a single break.

### More neighbors

Where records have gaps, the 10 best correlated neighbors often do not cover the
early years, and `RunConfig(max_neighbors=20)` can help. The figures below are
from a first study, whose simulations differ from those under
[years with few neighbors](#years-with-few-neighbors):

| | `max_neighbors=10` | 20 | 40 |
|---|---|---|---|
| DWD stations that change, temperature / precipitation | 44 / 25 % | 37 / 21 % | 37 / 18 % |
| Simulated temperature: breaks found / break-free stations corrected | 63 / 25 % | 90 / 13 % | 98 / 18 % |
| Simulated precipitation: breaks found / break-free stations corrected | 61 / 11 % | 78 / 8 % | 86 / 8 % |

Runs take 1.3 to 1.8 times as long with 20 and about 2.7 times with 40. A later
comparison found that
[`target_neighbors_per_year=5`](#years-with-few-neighbors), which adds stations
only for the years that lack them, finds more breaks than 20 neighbors, but has
the same risk in small networks. No choice is best for all data, so the default
stays at 10 neighbors. All figures of this section are for SNHT alone on annual
data of one region.

## Correction

Once breaks are detected, corrections are applied by `DetectionResult.normalize()`.
The `NormalizationConfig` controls:

- **min_years_from_end** — reject breaks within this many years of the series
  boundary; these are edge-effect artefacts (Hawkins 1977) that cannot be
  estimated reliably (default: 5, matching the detection-phase default)
- **min_relative_signal** — reject test results below this ratio of test
  statistic to critical value, even when statistically significant (default: 1.0)
- **consensus** — how many tests must agree post-hoc to accept a break
- **break_window_years** — tolerance (±years) for two tests to be considered
  in agreement on the same break year
- **tiebreak** — what to do when consensus is not reached
- **min_correction_magnitude** — ignore corrections below this threshold
- **max_corrections_per_station** — cap on the number of detected breaks applied per station (default: none); the strongest are kept

### Step size estimation

The correction factor $f$ is estimated from the Q-series itself, by comparing
its mean on either side of the detected break (leaving out what the
[tests left out](#outlying-values-near-an-end)):

$$\bar{Q}_{\text{before}} = \frac{1}{n_b} \sum_{t < t_{\text{break}}} Q_t,
\qquad
\bar{Q}_{\text{after}} = \frac{1}{n_a} \sum_{t \ge t_{\text{break}}} Q_t$$

The form of $f$ depends on the mode (González-Rouco et al. 2001, Eq. 5):

$$f_{\text{ratio}} = \frac{\bar{Q}_{\text{after}}}{\bar{Q}_{\text{before}}},
\qquad
f_{\text{diff}} = \bar{Q}_{\text{after}} - \bar{Q}_{\text{before}}$$

Neutral values are $f_{\text{ratio}} = 1$ and $f_{\text{diff}} = 0$ (no
correction).  Because the Q-series already cancels the shared climate signal
against the reference pool, $f$ isolates the station-specific shift.

### Applying the correction

**Ratio correction** (precipitation): multiply all values *before* the break
by the ratio factor:

$$P_t^{\text{corr}} = P_t \cdot f_{\text{ratio}}, \quad t < t_{\text{break}}$$

**Difference correction** (temperature): add the additive offset to all values
before the break:

$$T_t^{\text{corr}} = T_t + f_{\text{diff}}, \quad t < t_{\text{break}}$$

In both modes the values from the break year onwards are left unchanged.

## Benchmark on simulated networks

`benchmarks/procedure.py` runs the whole procedure on simulated station networks
with known breaks, for every test and consensus rule:

```bash
uv run python -m benchmarks.procedure
```

Each network has 10 stations with 60 years of annual values: a regional signal
that all share, a spatially correlated local part and noise of each station. Half
of the stations have breaks, 30 % of those two; sizes are 0.3–1.0 °C
(difference mode) or factors of e^0.08 to e^0.25 (ratio mode), and breaks lie at
least 7 years from the ends and 10 from each other. "With gaps" adds a common
trend, later starts, earlier ends and missing years. A break counts as found if
a correction lies within 2 years of it. The true series is the one at the level
of the last segment, and no constant offset is removed from the errors.

With the default SNHT, 60 networks per row (about 390 breaks):

| Networks | Breaks found | Break-free stations corrected | RMSE of broken series, raw → corrected |
|---|---|---|---|
| difference, complete | 92 % | 23 % | 0.51 → 0.08 °C |
| difference, with gaps | 90 % | 18 % | 0.50 → 0.09 °C |
| ratio, complete | 88 % | 21 % | 12.6 → 2.4 % of the mean |
| ratio, with gaps | 87 % | 14 % | 12.5 → 2.4 % of the mean |

**Stations without a break are often corrected too.** In the scenario
"no-breaks", where no station has a break, SNHT corrects 3–4 % of the stations,
about what `alpha=0.05` with the edge guard leads to expect. With breaks in half
of the stations it is 14–23 %. The main cause is the breaks in the neighbors:
they are part of the reference series, so a break of a neighbor can show up in
the Q-series of a station that has none. These corrections are mostly small (they
add an error of 0.03–0.04 °C or 0.6–0.9 % on average over all break-free
stations), but they are changes to series that were right. Few broken series end
up further from the truth than before (0–1 %). The optional
[final check](#final-check) reduces these corrections.

Other tests and consensus rules, all in difference mode with complete records.
"All six" runs all tests with the given `run_consensus`; "skip" normalizes with
the same `consensus` and `tiebreak="skip"` instead of the default normalization.

| Rule | Breaks found | Break-free stations corrected | RMSE of broken series | Stations corrected in networks without breaks |
|---|---|---|---|---|
| SNHT or Worsley alone | 92 % | 23 % | 0.08 °C | 4 % |
| Easterling–Peterson alone | 85 % | 9 % | 0.09 °C | 4 % |
| Buishand alone | 84 % | 21 % | 0.10 °C | 6 % |
| STARS alone | 79 % | 26 % | 0.14 °C | 11 % |
| Pettitt alone | 76 % | 18 % | 0.12 °C | 2 % |
| All six, `"any"` | 90 % | 37 % | 0.09 °C | 17 % |
| All six, `"any"`, skip | 73 % | 24 % | 0.17 °C | 16 % |
| All six, `"majority"` | 89 % | 14 % | 0.08 °C | 2 % |
| All six, `"majority"`, skip | 70 % | 6 % | 0.17 °C | 1 % |
| All six, `"unanimous"` | 75 % | 3 % | 0.13 °C | 0 % |
| All six, `"unanimous"`, skip | 58 % | 1 % | 0.22 °C | 0 % |

These numbers describe this simulation, with a shared signal and independent
noise from year to year; real networks can be harder.

## References

- González-Rouco et al. (2001), *J. Climate* 14(5):964–978. [doi:10.1175/1520-0442(2001)014<0964:QCAHOP>2.0.CO;2](https://doi.org/10.1175/1520-0442(2001)014<0964:QCAHOP>2.0.CO;2)
- Peterson & Easterling (1994), *Int. J. Climatol.* 14(6):671–679. [doi:10.1002/joc.3370140606](https://doi.org/10.1002/joc.3370140606) — first-difference reference series
- Hawkins (1977), *Biometrika* 64(2):279–288. [doi:10.1093/biomet/64.2.279](https://doi.org/10.1093/biomet/64.2.279) — edge-effect artefact in changepoint tests
- Alexandersson (1986), *J. Climatol.* 6(6):661–675. [doi:10.1002/joc.3370060607](https://doi.org/10.1002/joc.3370060607)
- Alexandersson & Moberg (1997), *Int. J. Climatol.* 17(1):25–34. [doi:10.1002/(SICI)1097-0088(199701)17:1<25::AID-JOC103>3.0.CO;2-J](https://doi.org/10.1002/(SICI)1097-0088(199701)17:1<25::AID-JOC103>3.0.CO;2-J)
- Khaliq & Ouarda (2007), *Int. J. Climatol.* 27(5):681–687. [doi:10.1002/joc.1438](https://doi.org/10.1002/joc.1438) — SNHT critical values
- Worsley (1982), *Biometrika* 69(2):297–302. [doi:10.1093/biomet/69.2.297](https://doi.org/10.1093/biomet/69.2.297) — improved Bonferroni inequality
- Siegmund & Yakir (2007), *The Statistics of Gene Mapping*, Springer — discrete-time correction
- Buishand (1982), *J. Hydrol.* 58(1–2):11–27. [doi:10.1016/0022-1694(82)90066-X](https://doi.org/10.1016/0022-1694(82)90066-X)
- Pettitt (1979), *Appl. Stat.* 28(2):126–135. [doi:10.2307/2346729](https://doi.org/10.2307/2346729)
- Worsley (1979), *J. Amer. Statist. Assoc.* 74(366):365–367. [doi:10.1080/01621459.1979.10482519](https://doi.org/10.1080/01621459.1979.10482519)
- Easterling & Peterson (1995), *Int. J. Climatol.* 15(4):369–377. [doi:10.1002/joc.3370150403](https://doi.org/10.1002/joc.3370150403)
- Rodionov (2004), *Geophys. Res. Lett.* 31, L09204. [doi:10.1029/2004GL019448](https://doi.org/10.1029/2004GL019448) — STARS sequential regime-shift test
