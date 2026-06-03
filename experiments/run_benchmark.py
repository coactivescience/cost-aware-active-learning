#!/usr/bin/env python3
"""
Run the full Coactive learning benchmark: every method × feedstock × seed.

Writes:
  results/benchmark.json   aggregates (mean/std/median, reached fraction) + raw tracks
  results/qualitative.json  single-seed runs with GP grids / EC^2 traces for the
                            qualitative figures
  paper/tables/main_results.tex, paper/tables/ablation.tex  (booktabs)

Usage:  python experiments/run_benchmark.py [n_seeds]
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coactive import run_campaign, METHODS  # noqa: E402

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(ROOT, "results"); os.makedirs(RESULTS, exist_ok=True)
TABLES = os.path.join(ROOT, "paper", "tables"); os.makedirs(TABLES, exist_ok=True)

FEEDSTOCKS = ["produced_water", "smco", "ndfeb"]
FS_LABEL = {"produced_water": "Produced water (Mg)", "smco": "SmCo (Sm)", "ndfeb": "NdFeB (Fe/REE)"}
METHOD_ORDER = ["coactive", "no_disc", "no_cost", "no_warm", "vanilla_bo", "random"]


def main(n_seeds=20):
    rng_seeds = list(range(n_seeds))
    agg = {fs: {} for fs in FEEDSTOCKS}
    tracks = {fs: {"coactive": [], "vanilla_bo": []} for fs in FEEDSTOCKS}

    for fs in FEEDSTOCKS:
        for mk in METHOD_ORDER:
            e2t, c2t, reached, best = [], [], [], []
            for s in rng_seeds:
                r = run_campaign(fs, mk, seed=s)
                sm = r["summary"]
                e2t.append(sm["exp_to_target"]); c2t.append(sm["cost_to_target"])
                reached.append(1.0 if sm["reached"] else 0.0); best.append(sm["best_metric"])
                if mk in ("coactive", "vanilla_bo"):
                    tracks[fs][mk].append(r["headline_track"])
            e2t, c2t = np.array(e2t, float), np.array(c2t, float)
            agg[fs][mk] = {
                "name": METHODS[mk].name,
                "exp_mean": float(e2t.mean()), "exp_std": float(e2t.std()),
                "exp_median": float(np.median(e2t)),
                "cost_mean": float(c2t.mean()), "cost_std": float(c2t.std()),
                "reached_frac": float(np.mean(reached)), "best_mean": float(np.mean(best)),
                "n": n_seeds,
            }

    # speedup factors vs vanilla BO
    for fs in FEEDSTOCKS:
        base = agg[fs]["vanilla_bo"]["cost_mean"]
        for mk in METHOD_ORDER:
            agg[fs][mk]["cost_speedup_vs_vanilla"] = base / agg[fs][mk]["cost_mean"]

    with open(os.path.join(RESULTS, "benchmark.json"), "w") as f:
        json.dump({"config": {"seeds": n_seeds, "feedstocks": FEEDSTOCKS, "methods": METHOD_ORDER},
                   "fs_label": FS_LABEL, "agg": agg, "tracks": tracks}, f)

    # qualitative single-seed runs (with grids / EC^2 traces) for the figures
    qual = {
        "ndfeb_coactive": run_campaign("ndfeb", "coactive", seed=0, keep_grids=True),
        "smco_coactive":  run_campaign("smco", "coactive", seed=0, keep_grids=True),
        "ndfeb_vanilla": run_campaign("ndfeb", "vanilla_bo", seed=0, keep_grids=False),
    }
    with open(os.path.join(RESULTS, "qualitative.json"), "w") as f:
        json.dump(qual, f)

    _write_tables(agg)
    _print_summary(agg)


def _bold(s):
    return r"\textbf{" + s + "}"


def _write_tables(agg):
    EOL = r" \\"
    PM = r" $\pm$ "
    # main results: cost- and experiments-to-target for Coactive learning vs vanilla vs random
    lines = [r"\begin{tabular}{llcc}", r"\toprule",
             r"Feedstock & Method & Experiments-to-target & Cost-to-target (\$)" + EOL, r"\midrule"]
    for fs in FEEDSTOCKS:
        for i, mk in enumerate(["coactive", "vanilla_bo", "random"]):
            a = agg[fs][mk]
            lab = FS_LABEL[fs] if i == 0 else ""
            exp_s = "{:.0f}".format(a["exp_mean"]) + PM + "{:.0f}".format(a["exp_std"])
            cost_s = "{:,.0f}".format(a["cost_mean"])
            name = a["name"]
            if mk == "coactive":
                name, exp_s, cost_s = _bold(name), _bold(exp_s), _bold(cost_s)
            lines.append(" & ".join([lab, name, exp_s, cost_s]) + EOL)
        lines.append(r"\midrule" if fs != FEEDSTOCKS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    with open(os.path.join(TABLES, "main_results.tex"), "w") as f:
        f.write("\n".join(lines))

    # ablation: cost-speedup vs vanilla for each component removed
    head = " & ".join([" "] + [FS_LABEL[f] for f in FEEDSTOCKS] + ["Mean"]) + EOL
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & \multicolumn{4}{c}{Cost-to-target speedup vs.\ Vanilla BO ($\times$)}" + EOL,
             r"\cmidrule(lr){2-5}", head, r"\midrule"]
    for mk in ["coactive", "no_disc", "no_cost", "no_warm"]:
        vals = [agg[fs][mk]["cost_speedup_vs_vanilla"] for fs in FEEDSTOCKS]
        cells = ["{:.2f}".format(v) for v in vals] + ["{:.2f}".format(float(np.mean(vals)))]
        name = METHODS[mk].name
        if mk == "coactive":
            name = _bold(name); cells = [_bold(c) for c in cells]
        lines.append(" & ".join([name] + cells) + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(TABLES, "ablation.tex"), "w") as f:
        f.write("\n".join(lines))


def _print_summary(agg):
    print(f"{'feedstock':18s} {'method':14s} {'exp2t':>14s} {'cost2t':>14s} {'reach':>6s} {'speedup':>8s}")
    for fs in FEEDSTOCKS:
        for mk in METHOD_ORDER:
            a = agg[fs][mk]
            print(f"{fs:18s} {mk:14s} {a['exp_mean']:6.0f}±{a['exp_std']:<6.0f} "
                  f"${a['cost_mean']:>8,.0f}±{a['cost_std']:<5.0f} {a['reached_frac']:.2f} "
                  f"{a['cost_speedup_vs_vanilla']:7.2f}x")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    main(n)
