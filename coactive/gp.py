"""
Gaussian Process regression: the surrogate at the heart of Coactive learning
(cost-aware active learning).

Pure NumPy, with no SciPy or PyTorch dependency, so it runs anywhere (laptop,
Cloud Run, CI) without a heavy install. It is the same exact-GP regression that
production Bayesian-optimization stacks build on GPyTorch/BoTorch, written here
from scratch with zero dependencies.

  * RBF kernel with Automatic Relevance Determination (per-dimension lengthscales)
  * Exact GP posterior via Cholesky factorisation
  * Hyperparameters (signal variance, lengthscales, noise) fit by maximising the
    log marginal likelihood with a small random-restart + coordinate refinement
    search (gradient-free, numerically robust on tiny datasets)

Reference: Rasmussen & Williams, "Gaussian Processes for Machine Learning" (2006).
"""

from __future__ import annotations

import numpy as np

_JITTER = 1e-6


def _rbf(X1: np.ndarray, X2: np.ndarray, lengthscales: np.ndarray, signal_var: float) -> np.ndarray:
    """ARD squared-exponential kernel."""
    ls = np.asarray(lengthscales, dtype=float).reshape(1, 1, -1)
    diff = (X1[:, None, :] - X2[None, :, :]) / ls
    sqdist = np.sum(diff ** 2, axis=-1)
    return signal_var * np.exp(-0.5 * sqdist)


class GaussianProcess:
    """Exact GP regression on standardised inputs/outputs.

    Inputs are normalised to the unit cube using supplied bounds; targets are
    z-scored. Predictions are returned in the original target units.
    """

    def __init__(self, bounds: np.ndarray):
        self.bounds = np.asarray(bounds, dtype=float)  # (d, 2)
        self.d = self.bounds.shape[0]
        self.lengthscales = np.ones(self.d)
        self.signal_var = 1.0
        self.noise_var = 1e-2
        self._fitted = False

    # ---- scaling helpers -------------------------------------------------
    def _to_unit(self, X: np.ndarray) -> np.ndarray:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return (np.asarray(X, dtype=float) - lo) / np.maximum(hi - lo, 1e-12)

    # ---- log marginal likelihood ----------------------------------------
    def _nll(self, Xn: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
        ls = np.exp(theta[: self.d])
        sv = np.exp(theta[self.d])
        nv = np.exp(theta[self.d + 1])
        n = Xn.shape[0]
        K = _rbf(Xn, Xn, ls, sv) + (nv + _JITTER) * np.eye(n)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e25
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
        data_fit = 0.5 * float(y @ alpha)
        complexity = float(np.sum(np.log(np.diag(L))))
        const = 0.5 * n * np.log(2 * np.pi)
        return data_fit + complexity + const

    def fit(self, X: np.ndarray, y: np.ndarray, n_restarts: int = 8, seed: int = 0) -> "GaussianProcess":
        X = np.asarray(X, dtype=float).reshape(-1, self.d)
        y = np.asarray(y, dtype=float).reshape(-1)
        self._X = X
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y)) or 1.0
        yz = (y - self.y_mean) / self.y_std
        self._yz = yz
        Xn = self._to_unit(X)

        rng = np.random.default_rng(seed)
        # theta = [log lengthscales (d), log signal_var, log noise_var]
        best_theta, best_nll = None, np.inf
        for _ in range(n_restarts):
            theta = np.concatenate([
                rng.uniform(np.log(0.08), np.log(1.5), size=self.d),
                [rng.uniform(np.log(0.3), np.log(2.0))],
                [rng.uniform(np.log(1e-3), np.log(0.2))],
            ])
            theta = self._coordinate_descent(Xn, yz, theta)
            nll = self._nll(Xn, yz, theta)
            if nll < best_nll:
                best_nll, best_theta = nll, theta

        self.lengthscales = np.exp(best_theta[: self.d])
        self.signal_var = float(np.exp(best_theta[self.d]))
        self.noise_var = float(np.exp(best_theta[self.d + 1]))

        # cache posterior factors
        K = _rbf(Xn, Xn, self.lengthscales, self.signal_var) + (self.noise_var + _JITTER) * np.eye(Xn.shape[0])
        self._L = np.linalg.cholesky(K)
        self._alpha = np.linalg.solve(self._L.T, np.linalg.solve(self._L, yz))
        self._Xn = Xn
        self._fitted = True
        return self

    def _coordinate_descent(self, Xn, yz, theta, iters: int = 30, step: float = 0.4) -> np.ndarray:
        """Gradient-free LML refinement: cheap and stable on small designs."""
        theta = theta.copy()
        cur = self._nll(Xn, yz, theta)
        for _ in range(iters):
            improved = False
            for j in range(len(theta)):
                for delta in (step, -step):
                    cand = theta.copy()
                    cand[j] += delta
                    nll = self._nll(Xn, yz, cand)
                    if nll < cur - 1e-9:
                        theta, cur = cand, nll
                        improved = True
            step *= 0.85
            if not improved:
                break
        return theta

    # ---- prediction ------------------------------------------------------
    def predict(self, Xstar: np.ndarray, return_std: bool = True):
        """Posterior mean (and std) in original target units."""
        if not self._fitted:
            raise RuntimeError("GP not fitted")
        Xn = self._to_unit(np.asarray(Xstar, dtype=float).reshape(-1, self.d))
        Ks = _rbf(Xn, self._Xn, self.lengthscales, self.signal_var)
        mean_z = Ks @ self._alpha
        mean = mean_z * self.y_std + self.y_mean
        if not return_std:
            return mean
        v = np.linalg.solve(self._L, Ks.T)
        var_z = self.signal_var - np.sum(v ** 2, axis=0)
        var_z = np.maximum(var_z, 1e-9)
        std = np.sqrt(var_z) * self.y_std
        return mean, std

    def sample_posterior(self, Xstar: np.ndarray, n_samples: int = 1, seed: int = 0) -> np.ndarray:
        """Draw joint posterior samples (for Thompson sampling)."""
        Xn = self._to_unit(np.asarray(Xstar, dtype=float).reshape(-1, self.d))
        Ks = _rbf(Xn, self._Xn, self.lengthscales, self.signal_var)
        mean_z = Ks @ self._alpha
        v = np.linalg.solve(self._L, Ks.T)
        Kss = _rbf(Xn, Xn, self.lengthscales, self.signal_var)
        cov = Kss - v.T @ v + 1e-6 * np.eye(Xn.shape[0])
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(cov)
        draws = mean_z[:, None] + L @ rng.standard_normal((Xn.shape[0], n_samples))
        return draws * self.y_std + self.y_mean
