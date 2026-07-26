#!/usr/bin/env python3
"""
Run the full Coactive learning benchmark: every method x feedstock x seed.

Methods compared:
  coactive        - two-stage policy: priced discrimination, then batch GP-UCB
  vanilla_oracle  - Oracle-pathway BO (given the correct pathway; upper reference)
  split_plate     - first plate split across candidate pathways, then BO
  vanilla_bo      - Commit-first BO (default pathway; simulated stress test)
  random          - random search (floor)
  no_disc/no_cost/no_warm - ablations

Writes:
  results/benchmark.json    aggregates (mean/std, reached, best-true) + tracks + true optima
  results/qualitative.json  single-seed runs with GP grids / EC^2 traces for figures
  paper/tables/main_results.tex, paper/tables/ablation.tex

Usage:  python experiments/run_benchmark.py [n_seeds]
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coactive import run_campaign, METHODS                  # noqa: E402
from coactive.campaign import stage_true_optimum, HEADLINE_STAGE  # noqa: E402
from coactive import simulators as sim                       # noqa: E402

HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(ROOT, "results"); os.makedirs(RESULTS, exist_ok=True)
TABLES = os.path.join(ROOT, "paper", "tables"); os.makedirs(TABLES, exist_ok=True)

FEEDSTOCKS = ["produced_water", "smco", "ndfeb"]
FS_LABEL = {"produced_water": "Produced water (Mg)", "smco": "SmCo (Sm)", "ndfeb": "NdFeB (Fe/REE)"}
METHOD_ORDER = ["coactive", "vanilla_oracle", "split_plate", "vanilla_bo", "random", "no_disc", "no_cost", "no_warm"]
TRACK_METHODS = ["coactive", "vanilla_oracle", "vanilla_bo"]


def main(n_seeds=20):
    agg = {fs: {} for fs in FEEDSTOCKS}
    tracks = {fs: {m: [] for m in TRACK_METHODS} for fs in FEEDSTOCKS}
    true_opt = {}
    for fs in FEEDSTOCKS:
        hid = HEADLINE_STAGE[fs]
        true_opt[fs] = round(stage_true_optimum(next(s for s in sim.get_feedstock(fs)["stages"]
                                                      if s["id"] == hid)), 2)
        for mk in METHOD_ORDER:
            c2t, bt, reach, e2t = [], [], [], []
            for s in range(n_seeds):
                r = run_campaign(fs, mk, seed=s); sm = r["summary"]
                c2t.append(sm["cost_to_target"]); bt.append(sm["best_true"])
                reach.append(1.0 if sm["reached"] else 0.0); e2t.append(sm["exp_to_target"])
                if mk in TRACK_METHODS:
                    tracks[fs][mk].append(r["headline_track"])
            c2t = np.array(c2t, float)
            agg[fs][mk] = {"name": METHODS[mk].name,
                           "cost_mean": float(c2t.mean()), "cost_std": float(c2t.std()),
                           "exp_mean": float(np.mean(e2t)),
                           "best_true_mean": float(np.mean(bt)), "reached_frac": float(np.mean(reach)),
                           "n": n_seeds}
    # cost ratio vs the commit-first baseline
    for fs in FEEDSTOCKS:
        base = agg[fs]["vanilla_bo"]["cost_mean"]
        for mk in METHOD_ORDER:
            agg[fs][mk]["cost_ratio_vs_default"] = base / agg[fs][mk]["cost_mean"]

    with open(os.path.join(RESULTS, "benchmark.json"), "w") as f:
        json.dump({"config": {"seeds": n_seeds, "feedstocks": FEEDSTOCKS, "methods": METHOD_ORDER},
                   "fs_label": FS_LABEL, "true_optimum": true_opt, "agg": agg, "tracks": tracks}, f)

    qual = {"ndfeb_coactive": run_campaign("ndfeb", "coactive", seed=0, keep_grids=True),
            "smco_coactive":  run_campaign("smco", "coactive", seed=0, keep_grids=True),
            "ndfeb_vanilla":  run_campaign("ndfeb", "vanilla_bo", seed=0, keep_grids=False)}
    with open(os.path.join(RESULTS, "qualitative.json"), "w") as f:
        json.dump(qual, f)

    _write_tables(agg, true_opt)
    _print_summary(agg, true_opt)


def _b(s):
    return r"\textbf{" + s + "}"


def _write_tables(agg, true_opt):
    EOL = r" \\"
    # Main: cost-to-target and best-true achieved, for the four headline methods.
    rows = [r"\begin{tabular}{llcc}", r"\toprule",
            r"Feedstock & Method & Cost-to-target (\$) & Best achieved (true)" + EOL, r"\midrule"]
    show = [("coactive", "Coactive learning"), ("vanilla_oracle", "Oracle-pathway BO"),
            ("split_plate", "Split-plate BO"), ("vanilla_bo", "Commit-first BO"), ("random", "Random search")]
    for fs in FEEDSTOCKS:
        unit = "%" if agg[fs]["coactive"].get("metric") == "purity" else ""
        for i, (mk, label) in enumerate(show):
            a = agg[fs][mk]
            lab = f"{FS_LABEL[fs]} (opt {true_opt[fs]:.1f})" if i == 0 else ""
            cost = "{:,.0f} $\\pm$ {:,.0f}".format(a["cost_mean"], a["cost_std"]); bt = "{:.1f}".format(a["best_true_mean"])
            if mk == "coactive":
                label, cost, bt = _b(label), _b(cost), _b(bt)
            rows.append(" & ".join([lab, label, cost, bt]) + EOL)
        rows.append(r"\midrule" if fs != FEEDSTOCKS[-1] else r"\bottomrule")
    rows.append(r"\end{tabular}")
    open(os.path.join(TABLES, "main_results.tex"), "w").write("\n".join(rows))

    # Ablation: cost-to-target for each Coactive variant (absolute $, not a ratio).
    rows = [r"\begin{tabular}{lccc}", r"\toprule",
            r"Method & " + " & ".join(FS_LABEL[f] for f in FEEDSTOCKS) + EOL,
            r"\cmidrule(lr){2-4}",
            r" & \multicolumn{3}{c}{Cost-to-target (\$)}" + EOL, r"\midrule"]
    for mk in ["coactive", "no_disc", "no_cost", "no_warm", "vanilla_bo"]:
        cells = ["{:,.0f}".format(agg[fs][mk]["cost_mean"]) for fs in FEEDSTOCKS]
        name = METHODS[mk].name
        if mk == "coactive":
            name = _b(name); cells = [_b(c) for c in cells]
        rows.append(" & ".join([name] + cells) + EOL)
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TABLES, "ablation.tex"), "w").write("\n".join(rows))


def _print_summary(agg, true_opt):
    for fs in FEEDSTOCKS:
        print(f"\n== {fs} (true optimum {true_opt[fs]}) ==")
        for mk in METHOD_ORDER:
            a = agg[fs][mk]
            print(f"  {mk:15s} ${a['cost_mean']:8,.0f}+/-{a['cost_std']:<5.0f} "
                  f"best_true={a['best_true_mean']:6.1f} reach={a['reached_frac']:.0%} "
                  f"ratio_vs_default={a['cost_ratio_vs_default']:.2f}x")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
