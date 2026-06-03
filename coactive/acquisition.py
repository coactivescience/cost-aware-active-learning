"""
Acquisition functions for the Coactive learning engine.

The optimisation layer is GP-UCB from Srinivas, Krause, Kakade & Seeger,
"Gaussian Process Optimization in the Bandit Setting: No Regret and Experimental
Design" (ICML 2010; ICML Test-of-Time Award 2020). We use the theoretically
motivated confidence schedule

    beta_t = 2 * log( |D| * t^2 * pi^2 / (6 * delta) )

for a finite candidate domain D (Theorem 1, discrete case). LogEI (the numerically
stable Expected Improvement of Ament et al., 2023) is included as a precision
alternative, and Thompson sampling supports high-throughput plate batches.

Coactive's differentiator lives in `cost_normalized`: every candidate is scored
by *expected utility per dollar*, so the loop can rationally trade a cheap
diagnostic against an expensive optimisation plate. This is the "missing
primitive" when cost-per-measurement is binding.
"""

from __future__ import annotations

import numpy as np


def _norm_pdf(z):
    return np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)


def _norm_cdf(z):
    # vectorised erf via numpy (no scipy)
    return 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))


def _erf(x):
    # Abramowitz & Stegun 7.1.26 (max abs error ~1.5e-7)
    x = np.asarray(x, dtype=float)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-ax ** 2)
    return sign * y


def beta_t(t: int, domain_size: int, delta: float = 0.1) -> float:
    """Srinivas et al. discrete-domain confidence schedule (returns sqrt(beta))."""
    t = max(t, 1)
    beta = 2.0 * np.log(domain_size * (t ** 2) * (np.pi ** 2) / (6.0 * delta))
    return float(np.sqrt(max(beta, 1e-6)))


def ucb(mean, std, sqrt_beta: float) -> np.ndarray:
    """GP-UCB acquisition."""
    return mean + sqrt_beta * std


def log_ei(mean, std, best_f: float, xi: float = 0.01) -> np.ndarray:
    """Log Expected Improvement (numerically stable EI)."""
    std = np.maximum(std, 1e-9)
    imp = mean - best_f - xi
    z = imp / std
    ei = imp * _norm_cdf(z) + std * _norm_pdf(z)
    ei = np.maximum(ei, 1e-12)
    return np.log(ei)


def expected_improvement(mean, std, best_f: float, xi: float = 0.01) -> np.ndarray:
    std = np.maximum(std, 1e-9)
    imp = mean - best_f - xi
    z = imp / std
    return imp * _norm_cdf(z) + std * _norm_pdf(z)


def cost_normalized(acq_values: np.ndarray, costs: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Coactive's cost-aware acquisition: expected utility per dollar.

    `acq_values` should be non-negative information/improvement utilities.
    """
    acq = acq_values - np.min(acq_values)        # shift to non-negative
    return acq / np.maximum(costs, floor)


def greedy_batch(mean, std, candidates, gp, *, strategy: str, best_f: float,
                 q: int, sqrt_beta: float, costs=None, seed: int = 0):
    """Select a batch of ``q`` candidates by sequential greedy selection.

    This is the sequential-greedy construction underlying qUCB / qLogEI. After
    each pick we approximate the effect of conditioning on a "kriging believer"
    observation (the posterior mean at the chosen point) by locally damping the
    posterior std around it, which discourages the next pick from piling onto the
    same peak. The damping is a lightweight stand-in for a full GP refit and keeps
    batch construction at O(q * |candidates|).

    Returns the indices of the selected candidates.
    """
    candidates = np.asarray(candidates, dtype=float)
    chosen_idx = []
    cur_mean = mean.copy()
    cur_std = std.copy()
    cur_best = best_f
    rng = np.random.default_rng(seed)

    for _ in range(q):
        if strategy == "ucb":
            acq = ucb(cur_mean, cur_std, sqrt_beta)
        elif strategy == "thompson":
            acq = gp.sample_posterior(candidates, n_samples=1, seed=int(rng.integers(1 << 30)))[:, 0]
        else:  # log_ei
            acq = log_ei(cur_mean, cur_std, cur_best)

        # turn into a non-negative utility for cost normalisation
        util = acq - np.min(acq)
        if costs is not None:
            util = cost_normalized(acq, costs)

        # don't reselect
        for j in chosen_idx:
            util[j] = -np.inf
        pick = int(np.argmax(util))
        chosen_idx.append(pick)

        # Kriging-believer step: treat the posterior mean as the observed value,
        # then locally shrink the std near the pick to approximate conditioning.
        cur_best = max(cur_best, cur_mean[pick])
        span = np.ptp(candidates, axis=0) + 1e-9
        dist = np.linalg.norm((candidates - candidates[pick]) / span, axis=1)
        damp = 1.0 - np.exp(-(dist ** 2) / (2 * 0.12 ** 2))
        cur_std = cur_std * np.clip(damp, 0.05, 1.0)

    return chosen_idx
