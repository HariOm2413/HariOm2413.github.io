"""Simulated lab instruments with error and timing models."""
from __future__ import annotations
import numpy as np

MIN_VOL_UL, MAX_VOL_UL, WELL_CAPACITY_UL = 0.5, 100.0, 200.0


class LiquidHandler:
    """Air-displacement pipettor. Relative error grows at small volumes."""
    seconds_per_dispense = 3.0

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    @staticmethod
    def cv(volume_ul: float) -> float:
        return 0.01 + 0.05 / volume_ul

    def dispense(self, volume_ul: float) -> float:
        actual = volume_ul * (1 + self.rng.normal(0, self.cv(volume_ul)))
        return max(0.0, float(actual))


class PlateReader:
    """Absorbance-style reader with proportional and additive noise."""
    seconds_per_read = 45.0

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def measure(self, true_signal: float) -> float:
        return float(true_signal * (1 + self.rng.normal(0, 0.03)) + self.rng.normal(0, 0.005))
