#!/usr/bin/env python3
"""
Generate all paper figures (vector PDF) from results/.

  fig_convergence.pdf  best metric vs experiments, Coactive learning vs Vanilla BO, mean±std over seeds
  fig_ablation.pdf     cost-to-target speedup vs Vanilla BO, by ablation, per feedstock
  fig_surrogate.pdf    2D GP posterior mean + cost-aware acquisition (SmCo), with batch
  fig_ec2.pdf          EC^2 decision-region posterior over diagnostics (NdFeB)

Usage:  python experiments/make_figures.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, "..")
RESULTS = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# brand palette
NAVY, CYAN, CYAND, COPPER, GREEN, GREY = "#0E2A47", "#1F7895", "#5DA7C5", "#C76B2A", "#2B7A55", "#8A9BB1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "mathtext.fontset": "cm",
})
CMAP = LinearSegmentedColormap.from_list("coactive", ["#0a1426", NAVY, CYAN, CYAND, "#dff0fb"])
CMAP_A = LinearSegmentedColormap.from_list("acq", ["#0a1426", NAVY, CYAN, "#bdeaff", "#ffffff"])

B = json.load(open(os.path.join(RESULTS, "benchmark.json")))
Q = json.load(open(os.path.join(RESULTS, "qualitative.json")))
FS = B["config"]["feedstocks"]; FSL = B["fs_label"]


def _step_interp(track, xgrid, key="true"):
    """best-so-far step interpolation of a headline track onto xgrid."""
    xs = np.array([p["exp"] for p in track]); ys = np.array([p[key] for p in track])
    out = np.full(len(xgrid), np.nan)
    for i, x in enumerate(xgrid):
        m = xs <= x
        if m.any():
            out[i] = ys[m][-1]
    return out


def fig_convergence():
    """Best TRUE value found vs experiments, with the achievable optimum as a ceiling."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    series = [("vanilla_bo", COPPER, "Vanilla BO (default)"),
              ("vanilla_oracle", GREEN, "Vanilla BO (expert)"),
              ("coactive", CYAN, "Coactive learning")]
    for ax, fs in zip(axes, FS):
        tgt = _target_for(fs); metric = _metric_for(fs); opt = B["true_optimum"][fs]
        xmax = max(max(p["exp"] for p in t) for m in series for t in B["tracks"][fs][m[0]])
        xg = np.linspace(0, xmax, 80)
        for mk, color, lab in series:
            M = np.vstack([_step_interp(t, xg, "true") for t in B["tracks"][fs][mk]])
            mean = np.nanmean(M, axis=0); sd = np.nanstd(M, axis=0)
            ax.plot(xg, mean, color=color, lw=1.7, label=lab, zorder=3)
            ax.fill_between(xg, mean - sd, mean + sd, color=color, alpha=0.13, lw=0, zorder=1)
        ax.axhline(opt, ls="-", lw=1.0, color=GREY, alpha=0.8, zorder=2)      # achievable optimum
        ax.axhline(tgt, ls="--", lw=1.0, color="#444", alpha=0.7, zorder=2)   # target
        ax.set_title(FSL[fs], fontsize=8.5)
        ax.set_xlabel("experiments (wells)")
        ax.grid(True, color=GREY, alpha=0.16, lw=0.5)
        ax.set_ylabel("best true " + ("purity (%)" if metric == "purity" else "sep. factor"))
        if fs == "ndfeb":
            ax.set_yscale("log")
        ax.text(0.97, 0.97, "optimum", color=GREY, ha="right", va="top",
                transform=ax.transAxes, fontsize=7)
    axes[0].legend(frameon=False, loc="lower right", fontsize=6.8)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig_convergence.pdf")); plt.close(fig)


def _target_for(fs):
    return {"produced_water": 98.0, "smco": 86.0, "ndfeb": 150.0}[fs]


def _metric_for(fs):
    return "purity" if fs in ("produced_water", "smco") else "separation_factor"


def fig_ablation():
    """Cost-to-target by ablation (absolute dollars; log scale spans the NdFeB gap)."""
    methods = ["coactive", "no_disc", "no_cost", "no_warm", "vanilla_bo"]
    names = {"coactive": "Coactive", "no_disc": "w/o discovery", "no_cost": "w/o cost-aware",
             "no_warm": "w/o warm-start", "vanilla_bo": "Vanilla BO (default)"}
    colors = {"coactive": CYAN, "no_disc": COPPER, "no_cost": GREY, "no_warm": "#b58bd6",
              "vanilla_bo": "#9aa7b8"}
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    x = np.arange(len(FS)); w = 0.16
    for i, mk in enumerate(methods):
        vals = [B["agg"][fs][mk]["cost_mean"] for fs in FS]
        ax.bar(x + (i - 2) * w, vals, w, label=names[mk], color=colors[mk], edgecolor="white", lw=0.4)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels([FSL[f] for f in FS], fontsize=7.5)
    ax.set_ylabel("cost-to-target (\\$)")
    ax.legend(frameon=False, ncol=2, fontsize=6.8, loc="upper left")
    ax.grid(True, axis="y", color=GREY, alpha=0.18, lw=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ablation.pdf")); plt.close(fig)


def fig_surrogate():
    """SmCo 2D posterior mean + cost-aware acquisition, last GP-driven round."""
    run = Q["smco_coactive"]; stage = run["stages"][0]
    grd = None; observed = []; proposed = []
    for rd in stage["rounds"]:
        for b in rd["batch"]:
            observed.append(b["x"])
        if rd.get("grid") and rd["grid"]["d"] == 2:
            grd = rd["grid"]; proposed = [b["x"] for b in rd["batch"]]
    if grd is None:
        return
    x1 = np.array(grd["x1"]); x2 = np.array(grd["x2"])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for ax, key, cm, ttl in [(axes[0], "mean", CMAP, "GP posterior mean (Sm purity %)"),
                             (axes[1], "acq", CMAP_A, "cost-aware acquisition (info/\\$)")]:
        Z = np.array(grd[key])
        im = ax.pcolormesh(x1, x2, Z, cmap=cm, shading="auto", rasterized=True)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        obs = np.array(observed)
        ax.scatter(obs[:, 0], obs[:, 1], s=12, c="white", edgecolors="black", lw=0.4, zorder=3, label="observed")
        if proposed:
            pr = np.array(proposed)
            ax.scatter(pr[:, 0], pr[:, 1], s=30, marker="*", c="#bdeaff", edgecolors="black", lw=0.5, zorder=4, label="proposed batch")
        ax.set_title(ttl, fontsize=8)
        ax.set_xlabel("NaHCO$_3$ equiv."); ax.set_ylabel("NaOH equiv.")
    axes[1].legend(frameon=True, fontsize=6.8, loc="upper right", framealpha=0.85)
    fig.tight_layout(w_pad=1.5); fig.savefig(os.path.join(FIG, "fig_surrogate.pdf")); plt.close(fig)


def fig_ec2():
    """NdFeB EC^2 decision-region posterior across diagnostics."""
    disc = Q["ndfeb_coactive"]["discovery"]; steps = disc["steps"]
    hyps = ["Fe via oxalate", "Fe via hydroxide", "Direct REE precip."]
    colors = [GREEN, COPPER, GREY]
    # rows: prior + after each diagnostic
    rows = [[1/3, 1/3, 1/3]]
    labels = ["prior"]
    for i, s in enumerate(steps):
        cp = s["class_posterior"]
        rows.append([cp.get("0", 0), cp.get("1", 0), cp.get("2", 0)])
        labels.append(f"after assay {i+1}\n(${s['cost']:.0f})")
    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    bottom = np.zeros(len(rows))
    xpos = np.arange(len(rows))
    for c in range(3):
        ax.bar(xpos, rows[:, c], 0.62, bottom=bottom, color=colors[c], edgecolor="white", lw=0.6, label=hyps[c])
        bottom += rows[:, c]
    ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("decision-region posterior")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ec2.pdf")); plt.close(fig)


if __name__ == "__main__":
    fig_convergence(); print("✓ fig_convergence.pdf")
    fig_ablation();    print("✓ fig_ablation.pdf")
    fig_surrogate();   print("✓ fig_surrogate.pdf")
    fig_ec2();         print("✓ fig_ec2.pdf")
    print("figures →", FIG)
