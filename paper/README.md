# Manuscript

- `STPF_Preprint.pdf`: latest manuscript, including F01–F02E and the F01
  three-dimensional probe progression illustration.
- `STPF_Preprint.tex`: main LaTeX source.
- `table_*.tex`, `sections/`, `figures/`: manuscript inputs.

The PDF is the existing revised manuscript; the repository packaging does not
change the paper or its experimental claims.

## Build

From this directory, with a complete pdfLaTeX installation:

```bash
sh build.sh
```

The generated tables and figures are included, so no benchmark reruns are
required for compilation. For experimental regeneration, see
[the experiment archive](../experiments/README.md).

The F01 3D figure is a schematic worked example rather than a measured
benchmark trace. To regenerate it, run
`python ../experiments/F01/illustrate_f01.py`.
