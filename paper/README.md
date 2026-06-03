# Paper

**Cost-Aware Active Learning for Autonomous Materials Discovery: Unifying Noisy
Hypothesis Identification and No-Regret Optimization.**
Debajyoti Ray and Niranjan Srinivas (Coactive Science), 2026.

## Build

```bash
latexmk -pdf coactive.tex        # -> coactive.pdf  (12 pages)
```

Requires a standard TeX Live with `natbib`, `booktabs`, `mdframed`, and `amsthm`.
There is no external conference style file; the layout is self-contained.

## Regenerating figures and tables

The figures (`figures/*.pdf`) and result tables (`tables/*.tex`) are produced from
real benchmark runs, not hand-drawn:

```bash
cd ..
python experiments/run_benchmark.py 20    # -> results/*.json, paper/tables/*.tex
python experiments/make_figures.py        # -> paper/figures/*.pdf
```

## arXiv submission

Upload these files (arXiv compiles with `latexmk`):

```
coactive.tex  references.bib  coactive.bbl
figures/fig_convergence.pdf  figures/fig_ablation.pdf
figures/fig_surrogate.pdf    figures/fig_ec2.pdf
tables/main_results.tex      tables/ablation.tex
```

Including `coactive.bbl` is recommended so the bibliography renders even if arXiv
skips a BibTeX pass. Suggested primary class: `cs.LG` (cross-list `stat.ML` and
`cond-mat.mtrl-sci`).

> **Honesty note (also stated in the paper).** The empirical evaluation uses a
> simulator calibrated to the published PNNL CICERO results, not new wet-lab
> experiments. The paper is explicit about this in the abstract, Section 5, and
> Section 7.
