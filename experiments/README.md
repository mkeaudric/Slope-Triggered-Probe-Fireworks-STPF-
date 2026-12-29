# Experiment archive

Each directory preserves the implementation, configuration, results, and scripts
from the corresponding research stage. Their modules are intentionally independent
of the importable convenience package in `src/stpf/`.

| Stage | Instructions |
| --- | --- |
| F01 | [Original notes](F01/README.md) and [algorithm notes](F01/F01_README.md) |
| F02A | [README](F02A/README.md) |
| F02B | [README](F02B/README.md) |
| F02C | [README](F02C/README.md) |
| F02D | [README](F02D/README.md) |
| F02E | [README](F02E/README.md) |

Use Python 3.12 and install the pinned dependencies from the repository root
with `python -m pip install -r requirements.txt`. Run commands from the stage
directory specified by its README. Numerical library threading and hardware
affect timing. The included outputs allow analysis without performing all runs
again. Regeneration may overwrite existing CSVs and plots; retain a clean copy
if comparing fresh outputs with archived results.

The stage archives contain some earlier results reused for subsequent comparisons;
their contents are not all independent experiments. See the manuscript for
evaluation accounting, reuse and the distinction between old and prospective cases.

## F01 manuscript reproduction

From `experiments/F01/`, the full original reproduction sequence is:

```bash
python bench.py
python baselines.py
python f01_summarize.py
python extension.py
python analysis_extension.py
python demo.py
cp trace.png ../../paper/figures/probe_trace.png
python illustrate_f01.py
```

For analysis only, start with `analysis_extension.py`, using the saved combined
F01 and extension data. Two output paths were adjusted for the new repository
layout (`analysis_extension.py` and `illustrate_f01.py`). The original
optimizer code and archived numerical results are unchanged.
