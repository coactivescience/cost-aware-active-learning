#!/usr/bin/env python3
"""
Optimizer-quality check: GP-UCB vs random search, in isolation.

This isolates the *optimization* sub-problem (no discovery, no warm-start, identical
initial plate) to show that the GP-UCB baseline is a competent optimizer, and that
the reason it ties random search on cost-to-target in the main benchmark is the
*easiness of the target*, not a weak optimizer. We report (a) best TRUE value reached
vs round, and (b) plates-to-target as the target hardens.

Usage:  python experiments/optimizer_vs_random.py
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coactive import simulators as sim                # noqa: E402
from coactive.gp import GaussianProcess               # noqa: E402
from coactive import acquisition as acq               # noqa: E402

STAGE = sim.get_feedstock("smco")["stages"][0]
BOUNDS = np.array(STAGE["bounds"], float)
PEAK = float(np.max(sim.smco_purity(*np.meshgrid(np.linspace(0, 3, 200), np.linspace(0, 3, 200)))))


def _lhs(b, n, rng):
    d = len(b); cut = np.linspace(0, 1, n + 1); u = rng.uniform(size=(n, d))
    p = cut[:n, None] + u / n
    for j in range(d):
        rng.shuffle(p[:, j])
    lo = np.array([x[0] for x in b]); hi = np.array([x[1] for x in b])
    return lo + p * (hi - lo)


def _f(X):  # noiseless true surface
    return sim.smco_purity(X[:, 0], X[:, 1])


def best_true_by_round(method, seeds=60, rounds=5):
    out = np.zeros(rounds)
    for s in range(seeds):
        rng = np.random.default_rng(s)
        X = _lhs(BOUNDS, 8, rng); P = sim.observe(_f(X), rng, lo=0, hi=100)
        for r in range(rounds):
            if r > 0:
                if method == "ucb":
                    gp = GaussianProcess(BOUNDS).fit(X, P, seed=r)
                    cand = _lhs(BOUNDS, 800, rng); m, sd = gp.predict(cand)
                    idx = acq.greedy_batch(m, sd, cand, gp, strategy="ucb", best_f=float(P.max()),
                                           q=8, sqrt_beta=acq.beta_t(r, 800), costs=None, seed=r)
                    Xq = cand[idx]
                else:
                    Xq = _lhs(BOUNDS, 8, rng)
                X = np.vstack([X, Xq]); P = np.concatenate([P, sim.observe(_f(Xq), rng, lo=0, hi=100)])
            out[r] += _f(X).max()
    return out / seeds


def plates_to_target(method, T, seeds=60, maxr=8):
    tot = reach = 0
    for s in range(seeds):
        rng = np.random.default_rng(s)
        X = _lhs(BOUNDS, 8, rng); P = sim.observe(_f(X), rng, lo=0, hi=100)
        hit = None
        for r in range(maxr):
            if r > 0:
                if method == "ucb":
                    gp = GaussianProcess(BOUNDS).fit(X, P, seed=r)
                    cand = _lhs(BOUNDS, 800, rng); m, sd = gp.predict(cand)
                    idx = acq.greedy_batch(m, sd, cand, gp, strategy="ucb", best_f=float(P.max()),
                                           q=8, sqrt_beta=acq.beta_t(r, 800), costs=None, seed=r)
                    Xq = cand[idx]
                else:
                    Xq = _lhs(BOUNDS, 8, rng)
                X = np.vstack([X, Xq]); P = np.concatenate([P, sim.observe(_f(Xq), rng, lo=0, hi=100)])
            if P.max() >= T:
                hit = r + 1; break
        if hit:
            tot += hit; reach += 1
    return tot / max(reach, 1), reach / seeds


if __name__ == "__main__":
    print(f"SmCo surface, true peak = {PEAK:.1f}\n")
    u, r = best_true_by_round("ucb"), best_true_by_round("random")
    print("best TRUE value by round (mean over 60 seeds):")
    print("  round   :", "  ".join(f"{i+1:5d}" for i in range(5)))
    print("  GP-UCB  :", "  ".join(f"{v:5.1f}" for v in u))
    print("  Random  :", "  ".join(f"{v:5.1f}" for v in r))
    print(f"\n  GP-UCB advantage at round 5: {u[-1]-r[-1]:+.1f} purity points\n")
    print("plates-to-target as the target hardens (toward the 92.0 peak):")
    print(f"  {'target':>8} {'GP-UCB':>16} {'Random':>16}")
    for T in [86, 88, 90, 91.5]:
        pu, ru = plates_to_target("ucb", T); pr, rr = plates_to_target("random", T)
        print(f"  {T:>8} {pu:6.2f} ({ru:3.0%} reach) {pr:6.2f} ({rr:3.0%} reach)")
