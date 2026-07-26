"""
CICERO-inspired synthetic feedstock simulators, constrained by selected endpoints of
(Ritchhart, Allec, ... Ziatdinov, Nakouzi, "Agentic workflow enables the
recovery of critical materials from complex feedstocks via selective
precipitation", 2603.15491v1).

Each simulator returns *noisy* assay outcomes (purity / yield / separation
factor), with measurement noise in the 4.0-7.6% band the paper reports for
the automated ICP-MS pipeline. The reported optima are reproduced:

  * Produced water:  99.4% pure Mg(OH)2 at 86% yield, ~3.4 eq NaOH.
  * SmCo:            Sm purity ~85th pct (R1) improving to ~89% at 92->99%
                     yield (R2) over NaHCO3 x NaOH.
  * NdFeB:           oxalate gives >99% pure REE at 93% yield, Fe sep factor
                     ~200; Nd/Pr sep factor up to 1.35 (strong oxalate, weak pH).
"""

from __future__ import annotations
import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------
# Feedstock compositions (ppm): from the paper / SI
# --------------------------------------------------------------------------
COMPOSITIONS = {
    "produced_water": {
        "Ca": 13000, "Na": 6000, "Mg": 1840, "Sr": 450, "Cu": 8, "Ba": 2,
    },
    "smco": {
        "Sm": 165000, "Co": 220000, "Fe": 12000, "Cu": 9000,
    },
    "ndfeb": {
        "Fe": 62000, "Nd": 23800, "Pr": 5900, "B": 920, "Co": 470, "Dy": 27, "Tb": 16,
    },
}


# --------------------------------------------------------------------------
# PRODUCED WATER: Mg via NaOH (1D: NaOH equivalents)
# --------------------------------------------------------------------------
def pw_purity(eq):
    eq = np.asarray(eq, dtype=float)
    # gentle low side (lower NaOH also gives high-purity Mg, paper), sharper
    # high side, with Ca co-precipitation only crashing purity well above ~4.5 eq
    coef = np.where(eq <= 3.4, 0.8, 2.0)
    quad = 99.4 - coef * (eq - 3.4) ** 2
    drop = 99.4 - (99.4 - 41.0) * _sig((eq - 5.5) / 0.45)
    return np.minimum(quad, drop)


def pw_yield(eq):
    eq = np.asarray(eq, dtype=float)
    return 40.0 + 58.0 * _sig((eq - 2.4) / 0.7)


# --------------------------------------------------------------------------
# SmCo: Sm via NaHCO3 x NaOH (2D)
# --------------------------------------------------------------------------
def smco_purity(b, h):
    b = np.asarray(b, dtype=float); h = np.asarray(h, dtype=float)
    peak = 92.0
    g = np.exp(-0.5 * (((b - 2.1) / 0.62) ** 2 + ((h - 1.0) / 0.85) ** 2))
    return 34.0 + (peak - 34.0) * g


def smco_yield(b, h):
    b = np.asarray(b, dtype=float); h = np.asarray(h, dtype=float)
    return 55.0 + 44.0 * _sig((b + h - 1.6) / 0.7)


# --------------------------------------------------------------------------
# NdFeB: Stage A: Fe / REE separation (reagent choice + concentration)
#         Stage B: Nd / Pr separation (oxalate x pH)
# --------------------------------------------------------------------------
def ndfeb_feREE_sepfactor(conc, reagent):
    conc = np.asarray(conc, dtype=float)
    if reagent == "oxalate":
        # high, weak dependence across a wide concentration regime (~200)
        return 150.0 + 70.0 * _sig((conc - 0.6) / 0.5)
    else:  # hydroxide: ok at low conc, Fe inclusion (collapse) at high conc
        return 60.0 * np.exp(-0.5 * ((conc - 0.4) / 0.5) ** 2) + 8.0


def ndfeb_feREE_yield(conc, reagent):
    conc = np.asarray(conc, dtype=float)
    if reagent == "oxalate":
        return 70.0 + 23.0 * _sig((conc - 0.5) / 0.4)   # -> ~93%
    else:
        return 26.0 * _sig((conc - 0.2) / 0.3) + 4.0     # poor (~26%)


def ndfeb_ndpr_sepfactor(ox, pH):
    ox = np.asarray(ox, dtype=float); pH = np.asarray(pH, dtype=float)
    base = 1.0 + 0.35 * _sig((ox - 1.6) / 0.38)           # strong oxalate dep
    return base * (1.0 + 0.015 * (pH - 3.0))              # weak pH dep -> ~1.35


def ndfeb_ndpr_yield(ox, pH):
    ox = np.asarray(ox, dtype=float)
    return 75.0 + 20.0 * _sig((ox - 1.2) / 0.5)


# --------------------------------------------------------------------------
# Noisy observation wrapper
# --------------------------------------------------------------------------
def observe(value, rng, rel_noise=0.045, lo=None, hi=None):
    val = np.asarray(value, dtype=float)
    noisy = val + rng.normal(0, rel_noise * np.maximum(np.abs(val), 1e-6))
    if lo is not None or hi is not None:
        noisy = np.clip(noisy, lo, hi)
    return noisy


# --------------------------------------------------------------------------
# Feedstock registry: optimisation spaces + EC^2 discovery problem
# --------------------------------------------------------------------------
def get_feedstock(name: str) -> dict:
    if name == "produced_water":
        return {
            "name": "produced_water",
            "label": "Produced Water (Oilfield)",
            "composition": COMPOSITIONS["produced_water"],
            "stages": [{
                "id": "mg_recovery",
                "label": "Mg(OH)2 recovery",
                "reagent": "NaOH",
                "vars": ["NaOH equivalents"],
                "bounds": [[1.0, 6.0]],
                "warm_hint": [3.3],
                "purity_fn": lambda X: pw_purity(X[:, 0]),
                "yield_fn": lambda X: pw_yield(X[:, 0]),
                "metric": "purity",
                "target_purity": 98.0,
            }],
            # EC^2 discovery: which target metal to commit to?
            "hypotheses": [
                {"name": "Mg via NaOH (high conc, cheap)", "class_id": 0, "prior": 0.34,
                 "target": "Mg", "reagent": "NaOH"},
                {"name": "Cu (high per-atom value)", "class_id": 1, "prior": 0.33,
                 "target": "Cu", "reagent": "sulfide"},
                {"name": "Ca (dominant, low value)", "class_id": 2, "prior": 0.33,
                 "target": "Ca", "reagent": "carbonate"},
            ],
            "tests": [
                {"name": "Technoeconomic screen (value x conc x recovery cost)",
                 "cost": 120.0,
                 # outcomes: [Mg-favoured, Cu-favoured, Ca-favoured]
                 "likelihood": [[0.80, 0.12, 0.08],
                                [0.10, 0.78, 0.12],
                                [0.10, 0.10, 0.80]]},
                {"name": "ICP-MS concentration profile", "cost": 60.0,
                 "likelihood": [[0.70, 0.05, 0.25],
                                [0.20, 0.55, 0.25],
                                [0.15, 0.05, 0.80]]},
            ],
            "winning_class": 0,
            # Mg is the obvious target here, so a committed default agrees with
            # the expert; discovery adds no cost benefit on this feedstock (only overhead).
            "baseline_choice": 0,
        }

    if name == "smco":
        return {
            "name": "smco",
            "label": "SmCo Magnet Leachate",
            "composition": COMPOSITIONS["smco"],
            "stages": [{
                "id": "sm_recovery",
                "label": "Sm carbonate/hydroxide recovery",
                "reagent": "NaHCO3 + NaOH",
                "vars": ["NaHCO3 equiv", "NaOH equiv"],
                "bounds": [[0.0, 3.0], [0.0, 3.0]],
                "warm_hint": [2.05, 1.0],
                "purity_fn": lambda X: smco_purity(X[:, 0], X[:, 1]),
                "yield_fn": lambda X: smco_yield(X[:, 0], X[:, 1]),
                "metric": "purity",
                "target_purity": 86.0,
            }],
            "hypotheses": [
                {"name": "Sm via NaHCO3+NaOH", "class_id": 0, "prior": 0.4,
                 "target": "Sm", "reagent": "NaHCO3 + NaOH"},
                {"name": "Co via hydroxide", "class_id": 1, "prior": 0.35,
                 "target": "Co", "reagent": "NaOH"},
                {"name": "Co/Sm co-precip (no separation)", "class_id": 2, "prior": 0.25,
                 "target": "mixed", "reagent": "NaOH"},
            ],
            "tests": [
                {"name": "Carbonate color probe (Sm colorless vs Co pink/blue)",
                 "cost": 90.0,
                 "likelihood": [[0.82, 0.10, 0.08],
                                [0.12, 0.78, 0.10],
                                [0.30, 0.25, 0.45]]},
                {"name": "Value/criticality screen", "cost": 70.0,
                 "likelihood": [[0.72, 0.18, 0.10],
                                [0.25, 0.60, 0.15],
                                [0.30, 0.30, 0.40]]},
            ],
            "winning_class": 0,
            # Sm is the intended target; default agrees with the expert here too.
            "baseline_choice": 0,
        }

    if name == "ndfeb":
        return {
            "name": "ndfeb",
            "label": "NdFeB Magnet Leachate",
            "composition": COMPOSITIONS["ndfeb"],
            "stages": [
                {
                    "id": "fe_removal",
                    "label": "Fe / REE separation",
                    "reagent": "oxalate",     # resolved by EC^2
                    "vars": ["reagent concentration (M)"],
                    "bounds": [[0.1, 2.0]],
                    "warm_hint": [1.1],
                    "purity_fn": lambda X: ndfeb_feREE_sepfactor(X[:, 0], "oxalate"),
                    "yield_fn": lambda X: ndfeb_feREE_yield(X[:, 0], "oxalate"),
                    "metric": "separation_factor",
                    "target_purity": 150.0,   # target sep factor
                },
                {
                    "id": "ndpr_split",
                    "label": "Nd / Pr separation",
                    "reagent": "oxalate + pH",
                    "vars": ["oxalate equiv", "pH"],
                    "bounds": [[0.0, 3.0], [1.0, 5.0]],
                    "warm_hint": [2.5, 3.2],
                    "purity_fn": lambda X: ndfeb_ndpr_sepfactor(X[:, 0], X[:, 1]),
                    "yield_fn": lambda X: ndfeb_ndpr_yield(X[:, 0], X[:, 1]),
                    "metric": "separation_factor",
                    "target_purity": 1.30,
                },
            ],
            "hypotheses": [
                {"name": "Fe removal via OXALATE", "class_id": 0, "prior": 0.34,
                 "target": "REE", "reagent": "oxalate"},
                {"name": "Fe removal via HYDROXIDE", "class_id": 1, "prior": 0.36,
                 "target": "REE", "reagent": "hydroxide"},
                {"name": "Direct REE precip (no Fe removal)", "class_id": 2, "prior": 0.30,
                 "target": "REE", "reagent": "direct"},
            ],
            "tests": [
                {"name": "Bench precip probe (REE pale vs Fe orange)", "cost": 110.0,
                 # outcomes: [clean REE, Fe-contaminated, mixed]
                 "likelihood": [[0.85, 0.07, 0.08],
                                [0.18, 0.70, 0.12],
                                [0.30, 0.45, 0.25]]},
                {"name": "Oxalate solubility screen", "cost": 75.0,
                 "likelihood": [[0.78, 0.12, 0.10],
                                [0.30, 0.55, 0.15],
                                [0.35, 0.40, 0.25]]},
            ],
            "winning_class": 0,
            "baseline_choice": 1,   # vanilla BO defaults to cheap hydroxide first
        }

    raise ValueError(f"unknown feedstock {name}")
