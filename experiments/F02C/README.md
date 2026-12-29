# F02C — Exact Spatial Indexing for STPF

## Goal
Preserve the complete F02B Q-lattice+peak search policy (including F02A adaptive
radius, quadratic validity gates, priorities, random stream, and oracle budget),
while reducing repeated history scans. The previous paper is not edited.

## Implementation
- F02B source is unchanged. `SpatialFireworks` subclasses it.
- A padded dense integer grid maps each observed coordinate to its exact insertion
  index, unobserved coordinates to -1. For radius r, cache all nonzero integer disk
  offsets as linear address displacements for a given grid stride.
- Hybrid switch: gather the local disk only if r<=48 and 2*pi*r^2<=t, where t is
  the number of observed points. Otherwise scan the history, since that is often
  faster when t is small. This threshold is a fixed heuristic, not tuned.
- Gather valid indices, sort by insertion index, then run exactly the original
  argpartition over the same distance sequence; this preserves tie resolution and
  floating-point regression order. Only observed fitness values are accessed.
- The peak grid replaces scanning all old exploded origins with a clipped
  Chebyshev-radius window count, preserving F02A's adaptive radii.
- F02C spatial is spatial/peak indexing alone. F02C full additionally tracks a
  dense frontier mask alongside the original pending set. The original model
  candidate matrix is evaluated first, pending scores masked, and the first
  argmax selected. This is equivalent to the first valid entry of the former
  stable descending sort. The algorithm still charges only unique paid queries.

No fitted model, trigger threshold, proposal count, or search direction was
changed. F02C is an implementation optimization rather than a new search rule.

## Exactness evidence
- `test_spatial.py`: complete traces, histories and common statistics on small
  grids, including constant objectives and tied distances, plus 4,896 neighbor
  comparisons at various radii, boundaries and k.
- Main 48 landscapes, 128 seeds, 500 queries: all 6,144 paired full trajectories
  and all five historical F02B checkpoints match exactly; 1,536 spatial-only
  trajectories also match their paired originals. The complete query sequence
  is checked directly via NumPy equality before SHA-256 is recorded.
- Scaling: 6 selected original landscapes, 4 seeds, B=2,000 and 5,000,
  all 48 three-way trajectory comparisons identical.
- Large scaling: 3 specified synthetic 512x512 landscapes, 2 seeds each at
  B=5,000,20,000,50,000. All 18 full trajectory pairs equal.
- All tests use deterministic objective arrays or functions, no access to
  unevaluated losses for indexing.

Main optimizer runs: 13,824; scaling runs: 144; large scaling runs: 36.
Total benchmark executions: 14,004, with 8,316,000 distinct-per-run paid
objective evaluations, excluding unit tests and synthetic lookup microbenchmark.

All F02B exact-hit and regret results remain unchanged at budget 500, including
79.7743% on the old 27 structured landscapes, 74.6094% on the prospective 8, and
78.59375% on the combined 35 (NMR 0.003501). The original continuous DE/CMA-ES
were not rerun. F02C does not establish a speed advantage over those comparators.

## Measured results
Process CPU time, not wall clock. Methods were run on the same host in paired,
rotating order, with one BLAS thread and multiple worker processes. For each
row, speedup is paired baseline mean / indexed mean. Different suites at the
same budget have different grid widths and objective distributions.

| Grid | Budget | Pairs | F02B mean CPU ms | F02C full mean CPU ms | Speedup | Fewer candidate locations inspected |
|---|---:|---:|---:|---:|---:|---:|
| 100x100 | 500 | 6144 | 24.04 | 24.51 | 0.981x | 32.10% |
| 100x100 | 2000 | 24 | 77.65 | 76.95 | 1.009x | 56.87% |
| 100x100 | 5000 | 24 | 236.19 | 224.30 | 1.053x | 71.69% |
| 512x512 | 5000 | 6 | 277.62 | 262.10 | 1.059x | 59.29% |
| 512x512 | 20000 | 6 | 925.99 | 826.55 | 1.120x | 85.20% |
| 512x512 | 50000 | 6 | 2175.02 | 1633.55 | 1.331x | 92.87% |

The last column counts grid slots inspected by the indexed gather or history
entries inspected by full scans relative to the same trajectory's full-history
equivalent, not equivalent CPU instructions. The 50,000 case saves about
24.9% CPU time, but only 3 landscapes and 2 seeds each were tested. The 500
case is ~1.94% slower; index bookkeeping outweighs lookup gains. Timing
bootstrap is descriptive (landscape resampling) rather than a universal
confidence statement. See timing_summary.csv and speedup_bootstrap.csv.

Isolated neighbor-query microbenchmark: fixed 512x512 lattice, uniformly
chosen observed points, 256 centers and three repeats per radius/history/method.
Radii 6,12,24,36,48. For radius 6, measured hybrid speedup relative to scan
ranges from 1.10x at 500 observations to 38.63x at 100,000; for radius 48 at
100,000 it is 2.47x. These values are isolated lookup speeds, NOT full optimizer
speedups. Uniform cloud geometry can differ drastically from clustered STPF
history. The full optimizer still pays regression and queue overhead.

## Complexity
Let B be distinct query budget, W grid width, R maximum neighborhood radius
(48 for the fixed F02B configuration), and r_m maximum model trust radius (12).
F02B neighborhood and peak scans take O(B^2) time in the worst case.
For F02C, each indexed disk contains O(R^2) cells. Sorting insertion indices
costs at most O(R^2 log(2R)), and selection/fitting uses bounded sample counts.
The fallback full scan triggers at t<2*pi*r^2 for r<=R, so its per-fit cost
is also O(R^2). Peak square count is O(near_radius^2). Full frontier candidate
argmax is O(r_m^2), avoiding the stable sort O(r_m^2 log(2r_m)) in F02B.
With bounded radii and constant proposal count per evaluation, the deterministic
internal work bound is O(W^2+B log(2B)+B R^2 log(2R)); initial dense arrays
account for W^2. Uniform unseen selection uses rejection, so literal worst-case
random-draw count is unbounded. Its expected total is O(B log(2B)) or O(B)
when B/W^2 stays bounded away from 1. Thus with fixed radii the expected
total internal complexity is O(W^2+B log(2B)), excluding objective cost.
This does not apply if radii grow with B or exceed the padded maximum (fallback
scan). Memory remains O(W^2+B) for fixed radii; extra padded int32 index and
peak/frontier masks are about 174 KB on W=100 (decimal bytes). The index's
int32 identifiers are suitable for tested grids, not arbitrary huge domains.

## Recommendation
Use F02B scan on short 500-query runs and F02C full for larger budgets.
The crossover threshold is machine/landscape-dependent, not a universal
claim. F02C allows subsequent research to increase budget while preserving
quality. Next F02D: global sharing of information among probes (keep F02C
as an exact engineering optimization and compare search-quality changes against
unmodified F02B on same budgets).

## Reproduce
Python 3.12, requirements.txt; use OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.
Run:

    python -m pip install -r requirements.txt
    python test_spatial.py
    python benchmark_f02c.py --workers 6
    python benchmark_large.py
    python microbenchmark_index.py
    python analyze_f02c.py

analysis uses saved CSV files. The ZIP contains original F02B trial archive,
local sources, full timing/trajectory hashes, checkpoints, test logs,
microbenchmark results, timing bootstrap and scaling plot. Benchmarks may
take several minutes depending on machine. All source files are plain Python.
