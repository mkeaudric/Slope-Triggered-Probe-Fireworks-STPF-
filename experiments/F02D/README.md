# F02D — Global Information Sharing for Slope-Triggered Probe Fireworks

## Research question
Can information from geographically separated probe trajectories improve exact
optimization on a finite two-dimensional integer grid, while retaining the
F02C local slope-triggered forks, adaptive explosion radii, guarded local
quadratic model, and exact spatial index?

## Fixed design
Fitness is the negative of benchmark loss. Every oracle call consumes one unit
of budget; no point is evaluated twice. Existing F02C machinery is inherited,
including urgent momentum/uphill pairs, ordinary rays, bracket confirmation,
local (unit) sparks and adaptive coarse sparks. Only the existing global
restart branch is modified.

Partition the grid into up to 10 × 10 cells. Each cell stores its highest-fitness
observed point, and a most recent improving observed secant ending in that cell
with Chebyshev length at most 16. This is a spatial archive, not a verified
partition into attraction basins. The archive uses only paid observations.

At any ordinary F02C global restart opportunity, toss an independent coin:
with probability 0.5 retain uniform restart, and with probability 0.5 attempt
the selected sharing mechanism. If no eligible unseen, unreserved proposal
exists, fall back to the original uniform restart. Each successful proposal
takes one ordinary restart slot and launches the usual probe(s), so it does
not increase the objective budget. The original 0.15 restart preference
when no urgent task exists is unchanged; the actual restart proportion also
depends on queue exhaustion. Shared probes are not given priority over urgent
tasks. Archive updates exclude artificial cross-region jumps from secant
learning.

* **Relay:** select an elite uniformly from the top third of occupied cell
  elites, choose a geographically distant partner from the top half
  (Chebyshev separation at least max(2, floor(W/10))), orient from worse to
  better, and round `lower + t*(higher-lower)` for t chosen from
  0.25, 0.5, 0.75, 1.25. At most six attempts.
* **Transport:** choose an anchor from the top third of cell elites and a
  recent successful observed secant ending in a distant cell (same separation
  rule). Try the actual donor vector, or twice that vector, at the anchor.
  Six attempts at most. The transfer assumes local directional evidence may
  generalize across regions; this is tested, not guaranteed.
* **Consensus:** fit a global quadratic least-squares model to at least 12
  occupied cell elites in normalized coordinates. Reject a rank-deficient or
  ill-conditioned design (condition number > 1000), relative residual > 0.25,
  non-negative-definite curvature, Hessian condition number > 1000, or a
  stationary point outside the domain. Around the rounded stationary point
  choose an unseen/unreserved point in a 5×5 neighborhood maximizing predicted
  fitness. No global optimality assertion follows from the fit, even if
  accepted.
* **Hybrid:** choose each of the three sharing techniques with probability 1/3
  at a sharing opportunity. If the selected technique fails, revert to
  uniform restart rather than selecting another technique.

A separate seeded random stream handles sharing decisions. With sharing
disabled (or share probability zero), the underlying random stream and exact
F02C trajectories remain unchanged.

## Evaluation protocol

* 48 previously defined landscapes (including stress and random controls)
  and nine prospective landscapes fixed before running, K01–K09, described
  in prospective.py; K09 is a permuted control.
* 128 trials per landscape and each STPF configuration, 500 distinct
  objective calls each; report checkpoints 25, 50, 100, 200, 500.
* Five STPF configurations: F02C, relay, transport, consensus, hybrid.
* Archived CMA-ES grid and DE per-landscape summaries and exact uniform
  sampling formulas on old landscapes; fresh seeded CMA-ES grid and DE on
  new cases using the unchanged F02B comparator implementations. No claim
  that these are the best possible modern implementations of CMA-ES or DE.
* Primary metric: exact discrete optimum hit proportion. Secondary: top 1%
  hit proportion (ties included) and normalized mean regret
  (best loss - minimum)/(maximum - minimum). Compare macro-averages across
  landscapes. Bootstrap resamples paired landscape-level differences 10,000
  times; intervals are descriptive, not corrected for testing several
  configurations, and not guarantees of performance on arbitrary functions.
* Timing is process CPU time (including solver initialization and archive
  overhead, trivial array objective), with rotation of method order. This is
  not end-to-end wall time nor performance on expensive real objectives.
* Stress suite includes a separate duplicate-like Step bowl; report the
  unique-stress subset as in F02B. Primary structured analysis excludes
  stress, unstructured and prospective control groups.

## Complexity
Let W be grid width, B evaluation budget, K at most 100 occupied archive
cells, and fix all local spatial and model radii as in F02C. Dense grid
initialization is O(W²). Archive insertion and secant recording are O(1)
per observed point; ranking elites is O(K log K) per sharing attempt, while
fixed-dimensional quadratic regression is O(K) in row count (constant
number of coefficients). Direction-transfer and relay candidate scans are
O(K) plus bounded proposal attempts. Candidate checks are O(1) with indexed
seen/frontier state. Thus sharing adds O(B K log K) time and O(K) auxiliary
storage in the worst number of restart opportunities, and retains the
F02C expected O(W² + B log B) internal bound for fixed K and B well below W²,
excluding oracle cost. Dense state remains O(W²+B); rejection sampling can
grow near complete grid exhaustion, so this is not a deterministic
worst-case time guarantee. Generalizing to higher-dimensional grids requires
a different sparse archive/index design.

## Reproduce

Python 3.12, pinned dependencies in requirements.txt.
From the extracted directory:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_sharing.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark_f02d.py --workers 7
python analyze_f02d.py
python timing_summary.py
```

Use PowerShell environment variable syntax on Windows or run in WSL.
Execution time depends on CPU. Benchmark and analysis files are included;
the archive CSVs are necessary for comparison and exact baseline replay.
No changes to the STPF preprint are part of F02D.

## Results (executed)

36,480 STPF runs (18,240,000 paid evaluations) and 2,304 prospective
comparator runs (1,152,000 paid evaluations): 19,392,000 primary benchmark
evaluations in total, plus tests. All 48 × 128 × 5 archived F02C checkpoints
matched exactly. Tests also verify causal sharing donors, no repeated oracle
call, correct cell elites, observed secants, disabled/zero-probability
trajectory equivalence, and small-grid/budget edge cases.

### Exact optimum hit rate at 500 evaluations

| Method | 35 previously studied structured | 8 prospective structured | 43 combined | Combined normalized mean regret |
|---|---:|---:|---:|---:|
| F02C | 78.59% | 83.69% | 79.54% | 0.006181 |
| F02D Relay | 83.35% | 82.42% | **83.18%** | 0.007737 |
| F02D Transport | 81.65% | **85.16%** | 82.30% | **0.006079** |
| F02D Consensus | 80.45% | 83.50% | 81.01% | 0.006170 |
| F02D Hybrid | 82.52% | 83.89% | 82.78% | 0.006265 |
| CMA-ES grid | 78.13% | 75.10% | 77.56% | 0.013933 |
| DE | 73.42% | 72.27% | 73.20% | 0.007639 |
| Random exact | 5.39% | 5.00% | 5.32% | 0.022203 |

Relay improves on F02C by 3.63 percentage points across the 43 structured
landscapes (paired landscape bootstrap descriptive 95% interval +0.67 to
+6.60 pp), CMA-ES grid by +5.61 pp (+1.00 to +10.72), and DE by +9.97 pp
(+5.10 to +15.23). But Relay is 1.27 pp worse on the eight prospective
landscapes than F02C, and its normalized regret worsens overall. Transport
improves on F02C by 2.76 pp overall (+1.40 to +4.20), and 1.46 pp on the
prospective group (-1.37 to +4.88); the latter interval includes no gain.
Transport also has the strongest combined mean normalized regret in this
comparison. Relay is therefore the observed exact-hit winner, not a universal
winner or a confirmed generalization improvement.

Consensus has a strong early-budget contribution: 24.78% exact hits at 50
evaluations vs 16.19% F02C and 2.76% CMA-ES grid. By 500 its advantage over
F02C is 1.47 pp. Only 7.31% of attempted consensus proposals passed the
validity/model gates and found an unseen unreserved target, but 7.99% of
paid consensus proposals immediately improved the incumbent. This conditional
rate does not establish causality. It reflects selective proposals. Relay
and Transport found a viable proposal in 99.56% and 88.84% of attempted
sharing slots. Shared paid queries averaged 32.02 (Relay), 28.56 (Transport),
2.36 (Consensus), 21.55 (Hybrid) of the 500-call budget.

Combined structured mean CPU time: F02C 28.20 ms, Relay 32.15 ms (+14.0%),
Transport 32.92 ms (+16.7%), Consensus 37.80 ms (+34.1%), Hybrid 34.75 ms
(+23.2%). All timings include instrumented wrapper initialization.
On the eight random/unstructured controls, all observed exact hit rates
lie near 5–7%; no systematic structural-information benefit is established.
The optimizer is still two-dimensional and discrete.

**Recommendation for F02E (not implemented or tested here):** budget-aware
and evidence-gated allocation of sharing opportunities. Consensus appears
promising early; Relay improves exact hits late on the aggregate; Transport
is the more robust observed compromise on prospective cases and mean regret.
These observations are hypotheses for a separately predeclared experiment,
not evidence that a phase-switched hybrid will win. Introduce another fresh
test suite to avoid adapting repeatedly to K01–K09.

The STPF preprint remains unchanged.
