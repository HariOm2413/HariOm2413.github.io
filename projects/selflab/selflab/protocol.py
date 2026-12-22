"""Protocol representation and validation (the 'compiler' front end)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from .devices import MIN_VOL_UL, MAX_VOL_UL, WELL_CAPACITY_UL

_WELL = re.compile(r"^([A-H])(1[0-2]|[1-9])$")


class ProtocolError(ValueError):
    def __init__(self, problems):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class Dispense:
    reagent: str
    well: str
    volume_ul: float


@dataclass(frozen=True)
class Incubate:
    minutes: float
    temp_c: float


@dataclass(frozen=True)
class Read:
    wells: tuple


@dataclass
class Protocol:
    name: str
    steps: list = field(default_factory=list)

    @property
    def n_dispenses(self) -> int:
        return sum(isinstance(s, Dispense) for s in self.steps)

    @property
    def incubation(self) -> Incubate:
        return next(s for s in self.steps if isinstance(s, Incubate))

    def validate(self) -> None:
        problems, volume, incubated, reads = [], {}, False, 0
        for i, s in enumerate(self.steps):
            if isinstance(s, Dispense):
                if not _WELL.match(s.well):
                    problems.append(f"step {i}: invalid well {s.well!r}")
                    continue
                if incubated:
                    problems.append(f"step {i}: dispense after incubation started")
                if not MIN_VOL_UL <= s.volume_ul <= MAX_VOL_UL:
                    problems.append(f"step {i}: volume {s.volume_ul} uL outside [{MIN_VOL_UL}, {MAX_VOL_UL}]")
                volume[s.well] = volume.get(s.well, 0.0) + s.volume_ul
                if volume[s.well] > WELL_CAPACITY_UL:
                    problems.append(f"step {i}: well {s.well} overfilled ({volume[s.well]:.1f} uL)")
            elif isinstance(s, Incubate):
                if incubated:
                    problems.append(f"step {i}: only one incubation per plate")
                if not 4 <= s.temp_c <= 60 or s.minutes <= 0:
                    problems.append(f"step {i}: incubation {s.minutes} min at {s.temp_c} C is not allowed")
                incubated = True
            elif isinstance(s, Read):
                reads += 1
                if not incubated:
                    problems.append(f"step {i}: read before incubation")
                problems += [f"step {i}: well {w} is empty" for w in s.wells if w not in volume]
            else:
                problems.append(f"step {i}: unknown step {s!r}")
        if not reads:
            problems.append("protocol never reads the plate")
        if problems:
            raise ProtocolError(problems)
