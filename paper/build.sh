#!/bin/sh
set -eu
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error STPF_Preprint.tex
pdflatex -interaction=nonstopmode -halt-on-error STPF_Preprint.tex
