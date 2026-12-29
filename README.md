# Slope-Triggered Probe Fireworks (STPF)

**A Gradient-Adaptive Branching Strategy for Discrete Black-Box Optimization**

Michael Audric · Research implementation and experimental companion

[Read the paper (PDF)](paper/STPF_Preprint.pdf) · [LaTeX source](paper/) · [Experiments](experiments/)

STPF explores deterministic two-dimensional integer grids using directional probes. When a sufficiently steep ascent is observed, it splits exploration between the current direction and a locally estimated ascent direction. At a local peak, it launches a fan of new probes. Subsequent variants introduce adaptive search scales, curvature estimation, exact spatial indexing, spatial information sharing, and adaptive allocation of sharing operators.

![Illustrative progression of STPF probes on a synthetic fitness hill](paper/figures/f01_probe_progression.png)

*F01: schematic example of the secant, ascent split, and peak-triggered branching. This is an illustration, not a measured benchmark trajectory.*

## Quick start

Python 3.11+ is supported by the package metadata; Python 3.12 is recommended to reproduce the experiments.

```bash
python -m pip install -e .
python examples/quickstart.py
```

```python
from stpf import minimize

def loss(x, y):
    return (x - 73)**2 + 3*(y - 31)**2

result = minimize(loss, width=100, budget=500,
                  seed=42, method="f02e-credit")
print(result.x, result.fun, result.nfev)
```

Use `maximize` for a maximization problem. Coordinates are integers in
`[0, width-1]` on each axis, with `width >= 4`. Choose a positive budget no larger than
`width**2`. The objective must be deterministic and return a finite scalar.
The optimizer queries points without replacement; the package returns the best point,
objective value, incumbent history, evaluated coordinates, evaluation count,
and diagnostics. Set `trace=True` for internal trace events (fitness sign and encoded
point IDs follow the research engines).

The convenience API selects the original research configuration. It does not introduce
a new optimizer or change the evaluation budget.

## Development stages

| Stage | Research contribution | API method(s) |
| --- | --- | --- |
| F01 | Slope-triggered branching and peak fireworks | `f01` |
| F02A | Adaptive probe radius and step length | `f02a-radius`, `f02a-step`, `f02a-both` |
| F02B | Curvature-aware direction and peak estimates | `f02b-qcompass`, `f02b-glattice`, `f02b-qlattice`, `f02b-qlattice-peak` |
| F02C | Exact spatial indexing | `f02c` |
| F02D | Spatial information sharing | `f02d-relay`, `f02d-transport`, `f02d-consensus`, `f02d-hybrid` |
| F02E | Adaptive selection of sharing operators | `f02e-phase`, `f02e-gated`, `f02e-credit` |

The default method is F02E Credit, chosen as a convenient starting point based on
the final experimental aggregate, not as a universally best optimizer.

## Selected experimental results

The final F02E study contains 66 landscapes, including 51 structured landscapes,
nine random/permuted controls, and six stress cases. The table reports mean exact-hit
rates on the 51 structured landscapes and on the eight prospective structured cases,
at a horizon of 500 distinct objective evaluations per run.

| Method | All 51 structured | Eight prospective |
| --- | ---: | ---: |
| STPF F02E Credit | 81.36% | 73.14% |
| STPF F02E Gated | 81.34% | 71.19% |
| STPF F02D Relay | 81.20% | 70.61% |
| STPF F02C | 77.76% | 68.16% |
| CMA-ES grid | 77.14% | 74.90% |
| Differential Evolution | 72.15% | 66.50% |

These are results from the implementations and landscapes documented in the paper.
They are not official CEC/BBOB results, and the comparisons do not establish general
superiority. In particular, CMA-ES grid outperformed Credit on the prospective
structured mean; Credit's aggregate exact-hit advantage over Relay is small, and its
normalized regret is not the best. Prior comparator outputs are reused where the
experimental protocol specifies reuse. See the manuscript and
[F02E experiment notes](experiments/F02E/README.md) for uncertainty, budgets, controls,
and timing qualifications.

## Repository layout

```text
src/stpf/           Importable implementations and convenience API
examples/           Minimal runnable example
tests/              API and evaluation-budget regression tests
experiments/F01/    Original F01 code, data, figures and analysis
experiments/F02A/   Adaptive radius/step experiments
experiments/F02B/   Curvature-aware experiments
experiments/F02C/   Exact spatial-indexing experiments
experiments/F02D/   Spatial sharing experiments
experiments/F02E/   Adaptive information-sharing experiments
paper/              Manuscript PDF, editable LaTeX, tables and figures
CITATION.cff        Software citation metadata
```

## Reproduction

For full experiments, use the pinned dependencies and the original stage instructions.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
cd experiments/F02E
python test_meta.py
python analyze_f02e.py
```

The last command rebuilds summaries and plots from the archived data. To rerun
the final benchmark itself (potentially long-running), use:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark_f02e.py --workers 4
python analyze_f02e.py
```

On Windows, set thread-count environment variables separately if needed.
Run each stage from its own directory; the archived modules intentionally remain
standalone so earlier experimental configurations are not silently changed.
See [experiment instructions](experiments/README.md) and
[manuscript build instructions](paper/README.md). Numerical-library differences can
affect floating-point ties and runtimes.

## Scope

The research currently concerns deterministic, finite, two-dimensional square
integer grids. It does not establish convergence rates or universal superiority,
and the results should not be extrapolated to general continuous or
high-dimensional optimization without further experiments.

## Citation and release

See [CITATION.cff](CITATION.cff) for citation metadata. The repository is packaged
as version 0.1.0; no arXiv identifier or Zenodo DOI is assigned in this package.
License selection is pending author confirmation; no open-source license is
asserted in this package.
