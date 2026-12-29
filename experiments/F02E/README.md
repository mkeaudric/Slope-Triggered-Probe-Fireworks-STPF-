# F02E — Adaptive Information Sharing for STPF

Continuation of F02D. The three fixed policies preserve the F02C local search,
F02D cell archive and 50% uniform restart reservation. Each accepted shared
proposal consumes one existing global restart evaluation.

## Policies

- **Phase:** w=(Relay,Transport,Consensus) is (.15,.15,.70) when t/B<.2,
  (.40,.40,.20) before .6, and (.60,.35,.05) thereafter.
- **Gated:** the same phase prior; after 45 queries without a new incumbent,
  use (.25,.65,.10). When Consensus fails, suppress that arm until four cell
  elite updates have occurred. If the first selected arm cannot supply an
  admissible candidate, try one alternative Relay/Transport arm, then fall
  back to uniform. At most two proposal attempts, one paid evaluation.
- **Credit:** same gate; weight by exp(3(mu-.25)), where mu=(S+.25)/(N+1).
  Update the chosen arm's S=.9*S+r, N=.9*N+1 after each outcome. Reward r=0 for
  failed proposals, 1 for incumbent improvement, .35 for anchor improvement,
  .05 for other paid proposals. The credit is a heuristic based on immediate
  observations, not a theoretical bandit regret guarantee.

Parameters and nine L01–L09 prospective objective formulas were fixed before
running; L09 is a permuted control. The other eight include anisotropic,
curved, discontinuous, multimodal and noisy deterministic landscapes.

## Experimental design

66 total landscapes (57 previous and 9 prospective), 128 seeds for every
applicable policy, 500 distinct queries per run, checkpoints at 25,50,100,200,500.
All three F02E policies on all 66; five earlier STPF policies and DE/CMA-ES-grid
rerun on new nine only. Old F02D results and checkpoint records are included
as archives, not counted as new runs. Seed streams match the archived STPF
runs on old cases. Random search is analytic without replacement. New STPF
runs: (66*3+9*5)*128=31,104; comparator runs: 9*2*128=2,304.
Total new objective evaluations: 16,704,000, excluding tests.

## Executed results

| Method | 43 old structured | 8 new structured | 51 combined | Combined NMR |
|---|---:|---:|---:|---:|
| F02C | 79.54% | 68.16% | 77.76% | .007605 |
| F02D Relay | 83.18% | 70.61% | 81.20% | .009451 |
| F02D Transport | 82.30% | 68.36% | 80.12% | .007959 |
| F02D Consensus | 81.01% | 69.53% | 79.21% | .007593 |
| F02D Hybrid | 82.78% | 70.70% | 80.88% | .008322 |
| F02E Phase | 82.85% | 71.00% | 80.99% | .008230 |
| F02E Gated | 83.23% | 71.19% | 81.34% | .009187 |
| F02E Credit | 82.89% | 73.14% | 81.36% | .008556 |
| CMA-ES grid | 77.56% | 74.90% | 77.14% | .015223 |
| DE | 73.20% | 66.50% | 72.15% | .009497 |

Credit is the observed marginal aggregate exact-hit winner, but its advantage
over Relay is only +0.15 percentage points, landscape bootstrap interval
[-1.09,+1.39]. On the eight prospective structured cases, Credit beats Relay
on seven, ties one, with +2.54 pp [1.07,4.20], and beats Transport by +4.79 pp
[2.15,7.13]. Credit still loses to CMA-ES grid on the prospective mean
(-1.76 pp), while its combined +4.21 pp vs CMA-ES grid has interval
[-.34,9.05]. These are unadjusted descriptive bootstrap intervals, conditional
on the landscape sample; no universal superiority claim. Mean normalized
regret is not improved over F02C or pure Consensus. On L03 narrow summit
beside decoy, F02C beats all sharing policies. Pure Consensus remains the
best low-budget exact-hit policy at 50 evaluations on the combined suite.

On the fresh eight only (all policies measured in the same run campaign),
mean process CPU time: F02C 27.24 ms, Relay 31.30 ms, Phase 35.21 ms,
Gated 36.19 ms, Credit 36.33 ms. For fixed radii and archive K<=100 the
expected internal complexity remains O(W²+B log B), excluding objective
cost; arm allocation is constant-state and bounded work per sharing slot.
No wall-clock claim vs external optimizers. The declared 500-query horizon
is used for every nested checkpoint; this is not equivalent to a run whose
total budget is separately set to 50 or 100.

## Reproduce
Python 3.12; requirements.txt pinned.
```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_meta.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark_f02e.py --workers 7
python analyze_f02e.py
```
Includes raw checkpoints, diagnostics, per-instance metrics, group summaries,
descriptive landscape bootstrap, paired hit contrasts, fresh timing, comparison
plot and recorded logs. The static archive excludes exact comparator raw
trials for old cases because their per-landscape summaries are reused from F02D.
