"""Hidden ground-truth assay: enzyme + substrate with substrate inhibition and a
temperature optimum. The optimizer never sees this function, only noisy readings."""
from __future__ import annotations
import numpy as np

TOPT = 38.0


def yield_fraction(enzyme_ul, substrate_ul, temp_c, minutes=30.0, total_ul=100.0):
    E = np.asarray(enzyme_ul, float) / total_ul
    S = np.asarray(substrate_ul, float) / total_ul
    T = np.asarray(temp_c, float)
    width = np.where(T < TOPT, 8.0, 5.0)           # denatures faster above the optimum
    f = np.exp(-((T - TOPT) / width) ** 2)
    k = 8.0 * minutes / 30.0
    return S * (1 - np.exp(-k * E * f / (0.08 + S + S * S / 0.15)))
