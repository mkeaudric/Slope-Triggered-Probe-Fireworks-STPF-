# F02B — Curvature-Aware Branching

Continuation of F02A adaptive-radius STPF. This experiment does not edit the
previous paper. All configurations preserve F02A radius adaptation; no forward
step enlargement is used.

## Model and safeguards

At an already observed anchor z, let u=(x-z)/s, where s is the farthest selected
neighbor distance. Select up to 24 nearest already evaluated points, from
radius max(3r,6) for trust radius r. Require at least eight noncentral
observations. Fit the centered quadratic via weighted least squares:

    f(x)-f(z) ≈ g_x u_x + g_y u_y + .5 H_xx u_x² + H_xy u_x u_y + .5 H_yy u_y²

Each residual is weighted by 1/||x-z||² (i.e. divide design rows and target by
distance). Require full rank 5, design condition number <= 1000 and relative
weighted in-sample residual <= 0.25. The fitted g and H are in scaled
coordinates, so physical gradient/Hessian are g/s and H/s². These safeguards
are heuristics, not certified approximation-error bounds. The fit needs only
cached evaluations. There is no extra oracle call for estimation and no access
to gradients, Hessians, unqueried losses or true optima.

For a fork of original step h, set r=max(2,min(12,ceil(sqrt(2)h))).
Lattice proposals are limited further to floor(s) to avoid extending beyond the
largest observed neighbor distance. For each integer offset within the
trust disk, predict the fitness increment; select the largest positive
prediction among feasible unseen and unreserved targets. Reject improvements
below a relative numerical tolerance. If the model or proposed candidate
fails, preserve the original linear second branch. Original momentum stays
unchanged. A successful oblique model probe resumes a compass ray in the
closest direction and approximately matching length; a downhill oblique
proposal does not declare a false unit peak. This is a changed continuation
policy relative to compass probes and a possible confound when comparing the
two geometries.

At a directional peak, the optional local model replaces at most ONE of
the four coarse sparks if it identifies an admissible improvement. The eight
unit sparks, the adaptive radius and remaining coarse directions are preserved.
The peak model uses r=min(radius,12). If no suitable proposal, keep all four
coarse sparks. Pending/visited deduplication and once-per-origin explosion
are maintained.

## Five fixed configurations

- F02A radius replay: model disabled; exact baseline.
- F02B Q-compass: use quadratic predicted secant slope for same 8 h-step compass
  candidates, falling back to F02A linear branch.
- F02B G-lattice: same quadratic-fit validity and trust region as Q-lattice,
  but ignore Hessian terms in candidate score. This comparison uses the fitted
  gradient component of the quadratic model, not F01's original linear fit.
- F02B Q-lattice: maximize full quadratic prediction at arbitrary lattice
  offsets, within bounded radius; fallback to F02A linear branch.
- F02B Q-lattice+peak: Q-lattice at forks, plus one model-guided coarse spark.

All thresholds, configurations and eight prospective landscape formulas were
fixed before the F02B run. No tuning was performed after inspecting its data.
The new suite intentionally emphasizes the earlier failure mode, so it is not
a representative random sample of all optimization problems.

## Experimental accounting

48 deterministic 100×100 landscapes: the 40 F01 instances, plus eight fixed
prospective F02B landscapes (J01–J08, definitions in new_landscapes.py).
Each of five STPF configurations receives 128 runs at 500 distinct paid
evaluations, nested checkpoints 25/50/100/200/500. The old 40 landscapes
use exactly the F02A seeds; prospective cases use 910000+1000i+j, where i is
the full dataset index and j is the trial. New DE and CMA-ES-grid baseline
runs use the exact F01 comparator configurations and separate RNG streams.

- STPF: 48 * 5 * 128 * 500 = 15,360,000 objective evaluations.
- New DE/CMA-ES-grid: 8 * 2 * 128 * 500 = 1,024,000 objective evaluations.
- Total comparison runs: 32,768; total paid evaluations 16,384,000.
- Additional targeted unit checks are not included in counts above.

The original DE/CMA-ES summarized rows are archived and not rerun. Exact
random search is analytical; references are discrete adaptations, not official
continuous reference implementations. Global minima and ranges are enumerated
only for scoring. All paid budgets and monotone best-so-far histories verified.
F02A radius replay checkpoint equality is tested against the archive, and
one full coordinate trajectory per landscape against the original implementation.

## Complexity

Let B be the distinct evaluation budget, and R the maximum model trust radius
(here R=12). Neighborhood scans O(B) per fit, plus constant-sized (<=24×5)
least squares in 2D. The lattice scoring uses at most O(R²) offsets and
O(R² log R) sorting per eligible event. Thus O(B² + B log B + B R² log R),
which is O(B²) with fixed R. Radius memory scanning adds O(B²) worst case
already present in F02A. Memory O(W²+B+R²) for grid width W. More dimensions
would require a different candidate strategy (full lattice enumeration grows
exponentially) and a larger quadratic design. CPU time in logs is per-process
diagnostic time from a concurrent run and not a standardized speed benchmark.

## Reproduce

Python 3.12. Tested requirements in requirements.txt. Run in this directory:

    python -m pip install -r requirements.txt
    python test_curvature.py
    python benchmark_f02b.py --workers 6
    python analyze_f02b.py

Use fewer workers on a laptop, and OPENBLAS_NUM_THREADS=1/OMP_NUM_THREADS=1
to avoid library oversubscription. Full benchmarks can take several minutes.
Analysis can run directly from supplied CSV.GZ files.

Files:
- fireworks.py, adaptive_fireworks.py: unchanged F01 and F02A.
- curvature_fireworks.py: F02B.
- new_landscapes.py: eight predeclared prospective objectives.
- benchmark_f02b.py, analyze_f02b.py, test_curvature.py: tests/experiments.
- f02a_trials.csv.gz, f02a_results.csv, all_results.csv: archived inputs.
- f02b_trials.csv.gz, f02b_diagnostics.csv.gz, fresh_comparator_trials.csv.gz:
  measured trial records.
- f02b_results.csv, comparison_results.csv, comparison_summary.csv,
  paired_landscape_bootstrap.csv, diagnostics_summary.csv: analysis.
- benchmark_comparison.png, benchmark.log, tests.log, analysis.log: plots/logs.

## Results

Each entry is a landscape-macro-averaged exact optimum hit rate (%) at 500
distinct objective evaluations.

| Method | Prior 17 | Additional 10 | Old 27 | Prospective 8 | Combined 35 | Stress 5 unique | Unstructured 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F02A radius replay | 78.63 | 66.72 | 74.22 | 53.03 | 69.38 | 43.44 | 6.70 |
| F02B Q-compass | 78.31 | 65.78 | 73.67 | 55.27 | 69.46 | 44.53 | 6.58 |
| F02B G-lattice | 78.68 | 68.83 | 75.03 | 58.50 | 71.25 | 49.38 | 6.81 |
| F02B Q-lattice | 81.25 | 71.25 | 77.55 | 68.46 | 75.47 | 52.81 | 6.81 |
| F02B Q-lattice+peak | 82.22 | 75.63 | 79.77 | 74.61 | 78.59 | 55.63 | 6.81 |
| DE | 74.95 | 68.13 | 72.42 | 76.76 | 73.42 | 49.38 | 7.14 |
| CMA-ES-grid | 76.98 | 78.20 | 77.43 | 80.47 | 78.13 | 55.16 | 6.70 |

Descriptive paired landscape bootstrap intervals (10,000 resamples of
landscapes conditional on trial means) for combined 35:

- Q-lattice+peak vs F02A: +9.22 pp [3.62, 15.89].
- Q-lattice vs G-lattice: +4.22 pp [1.52, 7.37].
- Q-lattice+peak vs Q-lattice: +3.125 pp [0.60, 6.09].
- Q-lattice+peak vs CMA-ES-grid: +0.47 pp [-6.18, 7.63].
- Q-lattice+peak vs DE: +5.18 pp [-0.98, 11.43].

Prospective eight: Q-lattice+peak gains 21.58 pp [5.18, 41.41] vs F02A,
improving on seven of eight instances. It still loses the prospective-suite
mean to CMA-ES-grid by 5.86 pp and DE by 2.15 pp. The combined marginal lead
over CMA-ES-grid and DE is inconclusive; results are not a claim of general
superiority. Five stress instances exclude Step Bowl, which has tied minima.

Specific improvements at budget 500:

| Instance | F02A Radius | Q-lattice+peak | DE | CMA-ES-grid |
|---|---:|---:|---:|---:|
| H01 rotated ill-conditioned | 32.03 | 95.31 | 97.66 | 97.66 |
| H02 rotated banana | 30.47 | 42.19 | 53.91 | 85.16 |
| J01 rotated quadratic k100 | 27.34 | 96.09 | 100.00 | 100.00 |
| J02 rotated quadratic k10000 | 35.16 | 96.09 | 92.19 | 92.19 |
| J04 rotated curved valley | 64.06 | 81.25 | 68.75 | 93.75 |
| J07 unequal Gaussian basins | 74.22 | 66.41 | 50.78 | 18.75 |

Mean normalized regret on combined 35 (lower better): F02A 0.002714,
Q-lattice 0.003322, Q-lattice+peak 0.003501, DE 0.004472, CMA-ES-grid
0.009793. Thus, the new model improves exact hits but worsens mean normalized
regret against F02A. A few larger failures can coexist with more exact
hits; the normalized regret cannot be omitted.

On the structured combined suite, Q-lattice+peak averages 67.02 fit attempts,
42.11 accepted fits, 27.81 fork-model proposals, 7.68 peak-model proposals,
34.89 paid model proposals, and 33.39 local improvements vs their respective
anchors per run. A local improvement is not necessarily a new global incumbent
(0.96 per run on average). Approximate CPU time per 500-query run in concurrent
execution is 43.15 ms vs 18.42 ms for F02A replay, about 2.34x. This is not a
wall-clock comparison against the other optimizers, and depends on the host,
objective cost, scheduling and BLAS configuration.

## Decision

Carry Q-lattice+peak (adaptive radius still on) into F02C as primary exact-hit
candidate, with F02A Radius and Q-lattice as controls. Maintain both exact hit
rate and normalized regret for evaluation. F02C should reduce repeated
neighborhood scans and candidate processing without changing query trajectories.
Subsequently test independent, standardized continuous/high-dimensional
benchmark adaptations and global information sharing. The current study
remains restricted to two-dimensional deterministic lattices.
