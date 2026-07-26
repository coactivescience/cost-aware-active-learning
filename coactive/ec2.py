"""
EC^2 (Equivalence Class Edge Cutting): the discovery layer of Coactive learning.

Implements the noisy Bayesian active-learning objective of Golovin, Krause &
Ray, "Near-Optimal Bayesian Active Learning with Noisy Observations"
(NeurIPS 2010). The decision problem here: given a fresh, expensive feedstock,
*which* (target metal, reagent chemistry) hypothesis should we commit a 96-well
optimisation campaign to?

Competing hypotheses are grouped into equivalence classes by the decision they
imply (same target+reagent => same class). We draw "edges" between every pair
of hypotheses in *different* classes, weighted by the product of their
posterior probabilities. Each cheap diagnostic assay, when observed, cuts the
edges between hypotheses its outcome renders inconsistent. EC^2 greedily runs
the assay with the largest expected reduction per dollar. Note: this implementation
evaluates the objective at the current posterior (posterior decision-region
impurity); no competitive-ratio guarantee is claimed for it.

When the posterior concentrates on a single equivalence class we stop
diagnosing and hand the winning chemistry to the GP-UCB optimisation layer.
"""

from __future__ import annotations

from typing import List, Dict
import numpy as np


class EC2Selector:
    def __init__(self, hypotheses: List[Dict], tests: List[Dict]):
        """
        hypotheses: [{name, class_id, prior, target, reagent}, ...]
        tests:      [{name, cost, likelihood}, ...] where `likelihood` is an
                    (n_hyp x n_outcome) row-stochastic matrix P(outcome | hyp).
        """
        self.hyp = hypotheses
        self.tests = tests
        self.n = len(hypotheses)
        self.classes = np.array([h["class_id"] for h in hypotheses])
        self.weights = np.array([h["prior"] for h in hypotheses], dtype=float)
        self.weights /= self.weights.sum()
        for t in tests:
            L = np.asarray(t["likelihood"], dtype=float)
            assert L.shape[0] == self.n, f"likelihood rows != hypotheses in {t['name']}"
            assert np.allclose(L.sum(axis=1), 1.0, atol=1e-6), f"rows of {t['name']} must sum to 1"
        # note: winning_hypothesis() returns the max-probability individual
        # hypothesis; when regions contain multiple hypotheses, act on
        # winning_class() (the aggregated decision region) instead.
        self.run_tests: List[str] = []

    # ---- edge-weight objective ------------------------------------------
    def _cross_edge_weight(self, w: np.ndarray) -> float:
        """Total weight of edges between hypotheses in *different* classes."""
        total = w.sum() ** 2
        same = 0.0
        for c in np.unique(self.classes):
            same += w[self.classes == c].sum() ** 2
        return 0.5 * (total - same)

    def expected_edges_cut(self, test: Dict) -> float:
        L = np.asarray(test["likelihood"], dtype=float)  # (n_hyp, n_out)
        w = self.weights
        before = self._cross_edge_weight(w)
        remaining = 0.0
        n_out = L.shape[1]
        for o in range(n_out):
            wo = w * L[:, o]                  # joint weight of hyp & outcome o
            remaining += self._cross_edge_weight(wo)
        return before - remaining

    # ---- greedy cost-aware selection ------------------------------------
    def next_test(self) -> Dict:
        """Pick the unused diagnostic maximising edges-cut per dollar."""
        best, best_score = None, -np.inf
        for t in self.tests:
            if t["name"] in self.run_tests:
                continue
            cut = self.expected_edges_cut(t)
            score = cut / max(t["cost"], 1e-6)
            if score > best_score:
                best_score, best = score, t
        return {"test": best, "edges_cut": self.expected_edges_cut(best) if best else 0.0,
                "score_per_dollar": best_score}

    # ---- Bayesian posterior update --------------------------------------
    def observe(self, test: Dict, outcome: int) -> np.ndarray:
        L = np.asarray(test["likelihood"], dtype=float)
        self.weights = self.weights * L[:, outcome]
        s = self.weights.sum()
        self.weights = self.weights / s if s > 0 else np.ones(self.n) / self.n
        self.run_tests.append(test["name"])
        return self.weights

    # ---- decision helpers -----------------------------------------------
    def class_posterior(self) -> Dict[int, float]:
        out = {}
        for c in np.unique(self.classes):
            out[int(c)] = float(self.weights[self.classes == c].sum())
        return out

    def winning_class(self):
        cp = self.class_posterior()
        c = max(cp, key=cp.get)
        return c, cp[c]

    def winning_hypothesis(self) -> Dict:
        return self.hyp[int(np.argmax(self.weights))]

    def is_confident(self, threshold: float = 0.9) -> bool:
        return self.winning_class()[1] >= threshold
