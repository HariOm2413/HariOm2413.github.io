"""Design space and experiment-selection strategies."""
from __future__ import annotations
import warnings
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from .assay import yield_fraction


class DesignSpace:
    """Enzyme (uL) x substrate (uL) x plate temperature (C), with e + s <= 95 uL
    so at least 5 uL of buffer fits in the 100 uL reaction."""

    def __init__(self):
        e, s = np.linspace(1, 60, 16), np.linspace(5, 80, 16)
        t = np.array([31., 35., 39., 43., 47.])
        g = np.array([(a, b, c) for a in e for b in s for c in t if a + b <= 95])
        self.grid = g
        self.lo, self.hi = g.min(0), g.max(0)

    def normalize(self, X):
        return (np.atleast_2d(X) - self.lo) / (self.hi - self.lo)

    def true_yield(self, X):
        X = np.atleast_2d(X)
        return yield_fraction(X[:, 0], X[:, 1], X[:, 2])

    @property
    def optimum(self) -> float:
        return float(self.true_yield(self.grid).max())

    def unseen(self, X):
        if len(X) == 0:
            return self.grid
        seen = {tuple(np.round(x, 6)) for x in X}
        return np.array([g for g in self.grid if tuple(np.round(g, 6)) not in seen])


class RandomSearch:
    def __init__(self, space: DesignSpace):
        self.space = space

    def propose(self, X, y, n, rng):
        cand = self.space.unseen(X)
        return cand[rng.choice(len(cand), n, replace=False)]


class BayesianOptimizer:
    """Gaussian-process expected improvement with kriging-believer batching."""

    def __init__(self, space: DesignSpace, xi: float = 0.01):
        self.space, self.xi = space, xi

    def _fit(self, X, y, seed):
        k = ConstantKernel(1.0) * Matern([0.3] * 3, nu=2.5) + WhiteKernel(1e-2)
        gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=1, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return gp.fit(self.space.normalize(X), y)

    def propose(self, X, y, n, rng):
        X, y = np.asarray(X, float), np.asarray(y, float)
        seed = int(rng.integers(2**31 - 1))
        picks = []
        for _ in range(n):
            gp = self._fit(X, y, seed)
            cand = self.space.unseen(X)
            mu, sd = gp.predict(self.space.normalize(cand), return_std=True)
            z = (mu - y.max() - self.xi) / np.maximum(sd, 1e-9)
            ei = (mu - y.max() - self.xi) * norm.cdf(z) + sd * norm.pdf(z)
            best = int(np.argmax(ei))
            picks.append(cand[best])
            X, y = np.vstack([X, cand[best]]), np.append(y, mu[best])  # believe the prediction
        return np.array(picks)
