# F01 — Slope-Triggered Probe Fireworks (STPF)

Prototype of the user's probe-fireworks concept: when a secant slope is steep, preserve the current motion with one probe and launch a second toward the estimated steepest uphill direction; refine a directional peak and emit multiple sparks from it. Maximization convention: fitness is minus the benchmark's minimization loss.

The name *Fireworks Algorithm* is already used for the 2010 Tan–Zhu optimizer (see https://technav.ieee.org/topic/fireworks-algorithm/). STPF is a provisional distinct name. Neither academic novelty nor superiority to established FWA variants is claimed.

## Run

Python 3.10+:
```
python -m pip install numpy pandas scipy matplotlib
python bench.py
python baselines.py
python summarize.py
python demo.py
```
The E01–E04 modules provide the existing 30 landscapes, random exact scoring and discrete E04 baseline algorithms. `combined_results.csv` in this archive is the historical E04 table; `combined_f01.csv` is the new benchmark.

## Rules and objective-query accounting

1. Initialize from a 4×4 coordinate partition, one unvisited sample per cell (16). Launch a fan at the best observed point, initially step 8. This initial launch is not a detected peak.
2. A probe task contains observed origin, candidate, direction, integer step, incoming-ascent flag, eligibility to fork and provenance. Eight compass directions are allowed; diagonal slope is normalized by Euclidean distance. All queued candidates are unvisited at time of enqueue and skipped if visited later. Queue priority is observed origin fitness, ties FIFO. Urgent momentum/ascent proposals are processed before normal queue/global restarts. Queue consumption and boundary halving do not evaluate an objective.
3. Let s=(fitness(candidate)-fitness(origin))/distance; initial scale is median absolute pairwise secant of the 16 initial samples. High slope means |s|>0 and |s|>=1.5*scale, then update scale=0.9*scale+0.1*|s|. A steep eligible ray enqueues a same-direction continuation even if current slope is negative, and attempts to enqueue an estimated steepest-ascent probe. Fork children cannot fork on the initial continuation of the same lineage; new refinement or spark tasks are eligible. Improvement without fork continues same ray.
4. Fit a weighted linear model centered at the just evaluated candidate using up to 12 nearest earlier observed points within max(3h,4), weighted by inverse squared distance, with a 2D rank check and ridge regularization. This estimates gradient, not its true value. Over feasible eight directions, maximize normalized directional dot product. If no identifiable 2D fit, no positive predicted ascent, candidate duplicates an existing/visited point, or direction matches momentum, no extra evaluation is enqueued. The diagnostics count gradient_distinct as enqueued extra uphill proposals and gradient_merged as positive-fit attempts that did not enqueue (including nonpositive predicted score, duplicate or boundary conditions); difference between forks and those counts can reflect unidentifiable gradients. It is not always possible to dispatch two distinct probes from one event.
5. At a non-improving ray, test if both same-distance neighbors along the ray have been observed and the origin's fitness is at least both. At step >1, enqueue half-step refinement, and the counterpart if a bracket exists. At step 1, an explicit two-sided directional bracket triggers fan-out at that origin. This is a weak directional local peak (ties allowed), not necessarily a full 2D local maximum or global maximum. An unobserved opposite neighbor can be queried solely to certify this bracket; it is **not** the second slope-fork probe, which goes uphill instead. Boundary cases are not declared peaks solely because they hit the boundary.
6. Fan once per origin: up to eight unit sparks and four coarse step-4 sparks, dropping duplicate or infeasible candidates and halving coarse steps if needed. A single-spark ablation instead emits at most one new feasible unit child at the peak. The initial launch and new-incumbent launches remain the same in this ablation. Diagnostics are scheduled spark counts, which may exceed executed spark queries at termination.
7. Global random exploration probability 0.15 when no urgent task; if queue exhausted, restart. A global sample launches one random ray, or a full initial-step fan on a new incumbent. This 0.15 is a control probability, not the realized global fraction.
8. All callbacks are synchronous and every objective query is unique in a trial. Offline evaluator alone knows the complete objective grid, extrema and targets. A trace visualization can show the full grid only after the run.

## Benchmark

30 E04 fields, 128 trials for each of three STPF variants and four fresh E04 reference policies (Hill climbing, DE, PSO, Adaptive directional). Exact random without replacement is analytic. The optimizer parameters were specified before the run; choices were not preregistered. Prior E04 landscapes are not new independent test sets. Baselines retain E04 dyadic initialization vs STPF's 4×4 equal-width partition; equal query and trial counts, not perfectly identical initial samples. Discrete PSO/DE use rounding, clipping and duplicate repair as in E04. Seed schedule differs by implementation; do not assume paired trial draws. No timing comparison or tuning. All loss values rounded to 12 decimals by E04 generator. Checkpoints 25, 50, 100, 200, 500; top target is loss <= 100th sorted point including ties; exact optimum also includes all ties. Step bowl (965 identical minima) excluded in the supplemental unique-optimum stress summary.

Three STPF variants: full, no steep fork (both special momentum and uphill fork disabled), and single spark (multi-fan at detected directional peak disabled, replaced with one child). Other rules fixed. The ablations do not isolate gradient from steep momentum separately.

11,520 new STPF runs; 15,360 fresh E04 stochastic runs. Total 26,880 runs and 13,440,000 objective calls. STPF checkpoint rows: 57,600. The independent summary script verifies reconstruction of top-hit, optimum and mean regret from STPF raw trials; all current programs assert unique within-trial queries. Baselines give aggregate rows, not raw trace data. Bootstrap intervals are across the observed landscapes conditional on their trial means, descriptive only.

## Results: exact optimum, 17 prior structured landscapes

| Method | 25 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|
| Random exact | 0.29% | 0.59% | 1.17% | 2.34% | 5.80% |
| STPF | 2.39% | 19.49% | 39.80% | 60.94% | 77.53% |
| STPF no steep fork | 2.21% | 17.05% | 35.20% | 56.89% | 73.76% |
| STPF single spark | 2.39% | 17.69% | 32.49% | 48.25% | 65.44% |
| Hill climbing | 1.15% | 13.97% | 61.08% | 64.71% | 68.43% |
| Adaptive directional | 0.97% | 11.72% | 57.08% | 61.12% | 65.95% |
| PSO | 0.55% | 2.07% | 6.25% | 18.38% | 38.74% |
| DE | 0.51% | 1.06% | 3.40% | 16.96% | 74.95% |

STPF at B=500 shows +3.77 percentage points vs no-fork and +12.09 vs single-spark. Against DE the difference is +2.57 points, with landscape bootstrap 2.5/97.5 quantiles approximately −7.77/+13.37 pp: no convincing advantage over DE in general. Against hill climbing difference +9.10 pp (2.48–16.41 pp across the observed landscape bootstrap). At B=100 hill climbing clearly has higher exact-optimum hit. On five unique-optimum stress fields B=500 STPF 44.53%, hill climbing 40.16%, DE 49.38%; STPF has lower average range-normalized regret (0.0337 vs 0.0410/0.0413). On unstructured controls B=500 STPF 5.69% optimum, exact random 5%; no systematic advantage claimed.

STPF averages 58.01 triggered forks, 10.74 distinct estimated uphill enqueue events, 26.54 directional bracket detections, 15.94 distinct peak bursts on the prior structured suite at B=500. Not all stored tasks complete before budget. The trace for Ackley is an illustrative actual run selected by fixed seed 103000, not a representative success guarantee.

Next: independently isolate momentum vs fitted uphill branch, learn step length and fan radius, implement multi-dimensional direction sampling without exponential compass enumeration, tune on a train split and compare on genuinely new benchmarks and canonical FWA variants. Steepness is not sufficient to identify globally promising basins; slope, curvature, local modality and probe diversity need to be considered.
