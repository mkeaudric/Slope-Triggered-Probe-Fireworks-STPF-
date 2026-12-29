# F02A — Adaptive Explosion Radius and Step Size

Experiment continuation of F01 Slope-Triggered Probe Fireworks (STPF).
The previous paper and its source remain unchanged.

## Question and design

Test two orthogonal mechanisms in a 2×2 factorial comparison. All configurations
use the same deterministic objective arrays, original F01 seeds, query limit,
initialization, steepness threshold, random-global probability, 8 compass directions
and local weighted linear fit. The only changes are the two controls below.

1. Adaptive radius: for a newly detected unit directional peak p, count q prior
   exploded origins within Chebyshev distance 4 of p (using the existing exploded
   set). Choose coarse radius r = 4 * 2^(I[q>=1]+I[q>=3]), i.e., 4, 8, or 16.
   Each explosion still proposes eight unit sparks and four coarse sparks in the
   same randomly selected directions; invalid boundary radii are halved as in F01.
   Previously seen/pending points are never re-evaluated. A repeated exact peak
   never explodes again. Directional peak origins are proxies for congestion, not
   proven basin identities.
2. Adaptive step: when a moving probe arrives after a prior improving segment
   (incoming=True) and its newest segment is improving, increase its forward
   step h to min(2h,16) only if 2<=h<16. If the new target is infeasible, seen
   or pending, fall back to original h. Steep descending momentum, uphill
   fitted branch and unit-resolution search do not change. F01's existing
   halving on non-improvement remains in place.
3. Both: combine (1) and (2).
4. F01 replay: both flags off, to verify the new implementation exactly reproduces
   F01 instead of implicitly changing the baseline.

Radius cutoffs and expansion rules are heuristic choices, fixed before this run,
not tuned against the result. The 40 landscapes come from the previous study;
the ten 'heldout' instances were additional to F01 development but are not
unseen for F02A. No new independent test suite was used.

## Benchmark

40 landscapes × 4 configurations × 128 trials × 500 distinct objective queries
= 10,240,000 paid evaluations (7,680,000 for three new variants and 2,560,000
for replay). Query checkpoints 25, 50, 100, 200, 500. Random and DE/CMA-ES-grid
comparison rows are archived from F01, not rerun. Every replay checkpoint matches
the archived F01 data exactly. All budgets, monotone incumbents and trial keys
were checked. See test_adaptive.py for radius/step/fallback and finite-grid tests.

### Exact optimum hit rate in percent, budget 500

| Method | 17 prior | 10 additional | 27 structured | 5 unique-optimum stress | 7 unstructured |
|---|---:|---:|---:|---:|---:|
| F01 replay | 77.53 | 65.23 | 72.97 | 44.53 | 5.69 |
| F02A radius | 78.63 | 66.72 | 74.22 | 43.44 | 6.70 |
| F02A step | 77.21 | 64.14 | 72.37 | 43.75 | 6.25 |
| F02A both | 78.49 | 64.84 | 73.44 | 43.44 | 7.14 |
| DE | 74.95 | 68.13 | 72.42 | 49.38 | 7.14 |
| CMA-ES-grid | 76.98 | 78.20 | 77.43 | 55.16 | 6.70 |
| Random exact | 5.80 | 5.00 | 5.50 | 5.00 | 5.00 |

The stress suite has six instances; Step Bowl has many tied minima and is
included in the full CSV but excluded from the unique-optimum stress row.

Structured-combined radius-only hit-rate delta vs F01 is +1.244 percentage
points; the descriptive landscape bootstrap (10,000 resamples, conditional on
observed trial means) is [-0.174,+2.778] pp. This is not evidence of universal
superiority. Radius-only normalized mean regret falls from 0.002862 to 0.002353
(17.8% relative reduction); both reduces NMR to 0.002254 (21.2%). Radius improves
Rastrigin from 58.59% to 67.19%, shifted Rastrigin from 46.88% to 60.16%, while
rotated ill-conditioned decreases from 35.94% to 32.03% and rotated banana from
34.38% to 30.47%. CMA-ES-grid remains stronger on the 10 additional instances.
Differences on unstructured random controls are sampling variability, not
evidence of exploiting random landscapes.

Radius-only changes mean per-run explosions from 17.91 to 16.42 on the 27
structured instances: about 6.82 at radius 4, 7.10 at radius 8, 2.50 at radius
16 (nominal sizes before boundary clipping), and 54.67 accepted coarse sparks
versus 55.08 for replay. Step-only averages 8.04 attempted enlargements and
6.58 accepted. These are scheduled proposals, not guaranteed paid queries.
Growing steps can overshoot the narrow valleys; the result is consistent with
that explanation but does not establish it causally.

## Complexity

For B paid queries, existing F01 gradient search takes O(B²) total in 2D in
the worst case; heap O(B log B), memory O(W²+B). Radius scan of existing
exploded set of K peak origins costs O(K) per new burst and O(K²) cumulatively;
K<=B, so no change to worst-case order. With fixed Chebyshev radius 4 an
alternative implementation could use 81 direct set membership checks per
burst, or spatial indexing. Adaptive forward steps add O(1) work per eligible
event; each paid query remains unique. CPU-time diagnostics are approximate
process-time measurements from a concurrent run of STPF variants only; no
conclusion about wall-clock speed versus archived DE/CMA-ES.

## Decision

Recommend carrying radius-only into F02B as a candidate, retaining F01 as a
control. Keep combined variant as a secondary NMR-focused alternative, and
do not adopt unconditional step expansion by default. Curvature-aware branching
is the next target; independently defined tests should follow.

## Reproduce

Python 3.12; NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8.
Inside this directory:

    python -m pip install -r requirements.txt
    python test_adaptive.py
    python benchmark_f02a.py --workers 6
    python analyze_f02a.py

The benchmark may use fewer worker processes (e.g. --workers 2 on a laptop).
Use OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 to avoid oversubscription.
Analysis alone uses the supplied compressed trial and diagnostic files.

- fireworks.py: unchanged F01 reference
- adaptive_fireworks.py: new F02A controls
- benchmark_f02a.py / test_adaptive.py / analyze_f02a.py: reproducible experiments
- all_results.csv / trials.csv.gz / extension_trials.csv.gz: archived F01 sources
- f02a_trials.csv.gz: 102,400 trial checkpoint rows
- f02a_diagnostics.csv.gz: 20,480 per-trial diagnostic rows
- f02a_results.csv: per-instance metrics
- f02a_summary.csv / comparison_summary.csv: macro-average results
- paired_landscape_bootstrap.csv: paired differences and descriptive intervals
- diagnostics_summary.csv: aggregate diagnostics
- comparison.png: hit-rate curves
- benchmark.log / analysis.log: verification logs
