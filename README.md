# Coactive Learning: Cost-Aware Active Learning for Autonomous Materials Discovery

Reference implementation, benchmark, and reproducibility code for the paper:

> **Cost-Aware Active Learning for Autonomous Materials Discovery: Unifying Noisy
> Hypothesis Identification and No-Regret Optimization.**
> Debajyoti Ray and Niranjan Srinivas (Coactive Science), 2026.
> [`paper/coactive.pdf`](paper/coactive.pdf)

*Coactive learning* (a contraction of **co**st-aware **active** learning) couples two
foundational active-learning results, one from each author, into a single closed
loop for autonomous wet-chemistry campaigns:

- **Discovery.** **EC²** noisy Bayesian active learning / adaptive submodularity
  (Golovin, Krause & Ray, NeurIPS 2010) selects the cheapest diagnostics that
  identify *which* decision region (target metal × reagent) to commit to.
- **Optimization.** **GP-UCB** no-regret Gaussian-process optimization (Srinivas,
  Krause, Kakade & Seeger, ICML 2010; Test-of-Time 2020) tunes the committed chemistry.
- **Unification.** A single **cost-normalized acquisition** (expected utility per
  dollar) arbitrates between cheap diagnostics and expensive optimization plates,
  plus cross-feedstock **warm-starting**.

On an autonomous-lab benchmark calibrated to the published PNNL CICERO results
(Ritchhart et al., 2026), Coactive learning **matches expert-guided Bayesian
optimization without being given the chemistry**, and on the feedstock where the
chemistry choice is non-obvious (NdFeB) it reaches target at **roughly one-fifth
the cost** of a discovery-free agent that commits to a plausible but wrong default
(hydroxide instead of oxalate, a failure mode CICERO itself documents).

> **What this repository is (and is not).** The "lab" here is a *calibrated
> simulator* of CICERO's published measurements, not new wet-lab experiments. The
> point is to isolate and benchmark the decision policy. `tests/test_coactive.py`
> checks the calibration against the paper's reported optima.

---

## 1. Prerequisites

| Need | Version used | For |
|------|--------------|-----|
| Python | 3.9 or newer (tested on 3.10) | engine, benchmark, tests |
| NumPy | >= 1.24 | the only runtime dependency of the engine |
| Matplotlib | >= 3.6 | regenerating paper figures (optional) |
| TeX Live | 2022 or newer, with `natbib`, `booktabs`, `mdframed`, `amsthm` | rebuilding the PDF (optional) |

No GPU, no PyTorch, no SciPy. The engine is pure NumPy and runs on a laptop in
seconds.

```bash
git clone <this-repo> && cd coactive-al
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

---

## 2. Reproduce the results in one minute

```bash
python tests/test_coactive.py            # (a) calibration + every-seed win checks
python experiments/run_benchmark.py 20   # (b) full benchmark -> results/ + paper tables
python experiments/make_figures.py       # (c) paper figures  -> paper/figures/*.pdf
python experiments/make_viewer.py        # (d) data for the minimal HTML viewer
```

Then open `app/index.html` in a browser to explore the campaigns interactively
(plain, no server required).

### (a) What the tests assert

`tests/test_coactive.py` passes when:

1. the simulators reproduce the CICERO optima (Mg(OH)₂ ~99% near 3.4 NaOH
   equivalents at ~86% yield; Sm purity peak ~92%; oxalate Fe/REE separation
   factor ~200 with hydroxide collapsing at high concentration; Nd/Pr separation
   up to ~1.34), and
2. on NdFeB, Coactive learning reaches target at **≥3× lower cost than the
   discovery-free default agent on every seed**;
3. across feedstocks, Coactive learning **matches expert-guided BO within 1.4×**
   and reaches **≥93% of the achievable optimum**; and
4. removing the discovery phase erases the NdFeB advantage (the dominant lever).

### (b) Expected benchmark output (20 seeds)

`run_benchmark.py` prints a table and writes `results/benchmark.json`. Cost-to-target
(\$) and best **true** value reached, against the achievable optimum:

| Feedstock (optimum) | Coactive | Vanilla BO (expert) | Vanilla BO (default) | Random |
|---|---|---|---|---|
| Produced water (99.2%) | $4,980 · 99.2 | $5,370 · 99.1 | $5,370 · 99.1 | $5,130 · 99.1 |
| SmCo (92.0%)           | $7,600 · 88.9 | $9,450 · 90.4 | $9,450 · 90.4 | $10,170 · 86.8 |
| NdFeB (216, sep.)      | $4,985 · 215.9 | $4,890 · 216.0 | **$24,090 · 215.9** | $24,090 · 215.2 |

Read this honestly: Coactive learning **ties the expert-guided baseline** everywhere
(it never needs to be told the chemistry), and its large win is concentrated on
**NdFeB**, where a discovery-free agent commits to the plausible default (hydroxide)
and must backtrack to oxalate — costing ~4.8× more. On produced water and SmCo the
target is obvious, so the expert and default baselines coincide and discovery is a
small overhead, not a saving (on the 1-D produced-water case random is competitive).
The script also writes the LaTeX tables consumed by the paper.

### (c) Figures

`make_figures.py` writes four vector PDFs to `paper/figures/`: the convergence-to-
optimum curves (best true value vs experiments, with the achievable optimum as a
ceiling), the ablation, the 2D GP surrogate with its acquisition surface, and the
EC² decision-region posterior. These are exactly the figures in the paper.

---

## 3. Rebuild the paper

```bash
cd paper
latexmk -pdf coactive.tex     # -> coactive.pdf (11 pages)
```

See [`paper/README.md`](paper/README.md) for the arXiv upload file list.

---

## 4. Using the framework

```python
from coactive import run_campaign, METHODS

# full method
r = run_campaign("ndfeb", "coactive", seed=0)
print(r["summary"])
# {'metric': 'separation_factor', 'target': 150.0, 'best_metric': 225.4,
#  'reached': True, 'exp_to_target': 100, 'cost_to_target': 4985.0, ...}

# baselines and ablations (drop one ingredient at a time):
#   coactive · no_disc · no_cost · no_warm · vanilla_bo · random
for name in METHODS:
    run_campaign("smco", name, seed=0)
```

A `Method` (see `coactive/campaign.py`) is just three booleans plus an acquisition
choice; toggling them is how the ablations are defined.

---

## 5. Repository layout

```
coactive/              the framework (NumPy only)
  gp.py                exact GP regression (RBF/ARD, Cholesky, marginal-likelihood fit)
  acquisition.py       GP-UCB (Srinivas beta-schedule), LogEI, Thompson, cost-normalized
  ec2.py               EC^2 edge-cutting decision-region identification (noisy AL)
  simulators.py        CICERO-calibrated feedstock ground truth + EC^2 problems
  campaign.py          closed-loop orchestrator + ablation/baseline configs (Method)
experiments/
  run_benchmark.py     methods x feedstocks x seeds -> results/*.json, paper tables
  make_figures.py      paper figures -> paper/figures/*.pdf
  make_viewer.py       data for the minimal HTML viewer -> app/data.js
app/                   minimal, dependency-free HTML viewer (open index.html)
paper/                 LaTeX source, figures, tables, references, compiled PDF
tests/                 reproducibility checks (calibration + every-seed wins)
results/               generated benchmark + qualitative JSON
```

---

## 6. Notes

- **Determinism.** Every script is seeded. `run_benchmark.py N` sweeps seeds `0..N-1`.
- **The interactive demo is elsewhere.** A richer, branded mission-control interface
  (animated closed loop, 96-well plate, live surrogate) is maintained in a separate
  repository for internal demonstrations. This repository ships only the plain
  `app/` viewer so the public release stays minimal and easy to audit.
- **Calibration honesty.** Results are in-silico, on response surfaces fit to
  CICERO's published numbers; this is stated in the paper's abstract, Section 5, and
  Section 7, and checked by the test suite.

## Citing

See [`CITATION.cff`](CITATION.cff). The methods this code builds on were published
over a decade ago; this implementation and benchmark are released under the
[MIT License](LICENSE).
