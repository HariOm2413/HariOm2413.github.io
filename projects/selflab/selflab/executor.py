"""Runs a validated protocol on the simulated instruments."""
from __future__ import annotations
from .assay import yield_fraction
from .devices import LiquidHandler, PlateReader
from .protocol import Dispense, Incubate, Protocol, Read


def execute(protocol: Protocol, lh: LiquidHandler, reader: PlateReader) -> dict:
    protocol.validate()
    wells: dict = {}
    temp = minutes = None
    readings: dict = {}
    for step in protocol.steps:
        if isinstance(step, Dispense):
            c = wells.setdefault(step.well, {})
            c[step.reagent] = c.get(step.reagent, 0.0) + lh.dispense(step.volume_ul)
        elif isinstance(step, Incubate):
            temp, minutes = step.temp_c, step.minutes
        elif isinstance(step, Read):
            for w in step.wells:
                c = wells[w]
                truth = yield_fraction(c.get("enzyme", 0.0), c.get("substrate", 0.0),
                                       temp, minutes, sum(c.values()))
                readings[w] = reader.measure(float(truth))
    return readings
