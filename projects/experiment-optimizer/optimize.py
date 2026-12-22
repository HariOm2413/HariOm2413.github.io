"""Gaussian process Bayesian optimization of a SIMULATED two-factor assay."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "assets"
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel

def assay(x):  # hidden yield surface, optimum = 1
    return np.exp(-((x[..., 0]-.72)**2/.04 + (x[..., 1]-.31)**2/.09))

g = np.linspace(0, 1, 51); grid = np.array([(a, b) for a in g for b in g])

def run(seed, guided, budget=25):
    rng = np.random.default_rng(seed)
    X = rng.random((5, 2)); y = assay(X) + rng.normal(0, .02, 5)
    while len(y) < budget:
        if guided:
            gp = GP(C(1)*Matern([.2, .2], nu=2.5) + WhiteKernel(1e-3), normalize_y=True).fit(X, y)
            mu, sd = gp.predict(grid, return_std=True)
            z = (mu - y.max() - .01) / (sd + 1e-9)
            x = grid[np.argmax((sd*(z*norm.cdf(z) + norm.pdf(z))))]
        else:
            x = rng.random(2)
        X = np.vstack([X, x]); y = np.append(y, assay(x) + rng.normal(0, .02))
    return np.maximum.accumulate(assay(X))

bo = np.mean([run(s, True) for s in range(20)], 0)
rd = np.mean([run(s, False) for s in range(20)], 0)
print(f"best true yield after 25 runs: BO {bo[-1]:.3f}, random {rd[-1]:.3f}")
plt.figure(figsize=(5, 4)); n = range(1, 26)
plt.plot(n, bo, label="Bayesian optimization"); plt.plot(n, rd, label="random search")
plt.xlabel("Experiments"); plt.ylabel("Best true yield"); plt.legend()
plt.savefig(OUT / "optimizer.png", dpi=140, bbox_inches="tight")
