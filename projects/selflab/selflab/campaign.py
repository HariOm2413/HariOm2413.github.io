"""The closed loop: propose -> compile protocols -> schedule robots -> execute -> learn."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .devices import LiquidHandler, PlateReader
from .executor import execute
from .optimizer import BayesianOptimizer, DesignSpace, RandomSearch
from .protocol import Dispense, Incubate, Protocol, Read
from .scheduler import Task, makespan, schedule, sequential_time
from .store import Store

CAPACITY = {"liquid_handler": 1, "incubator": 2, "reader": 1}
INCUBATION_MIN, REACTION_UL = 30.0, 100.0
WELLS = [f"{r}{c}" for r in "ABCDEFGH" for c in range(1, 13)]


@dataclass
class Plate:
    name: str
    protocol: Protocol
    wells: dict  # well -> condition row (enzyme_ul, substrate_ul, temp_c)


@dataclass
class RoundLog:
    index: int
    n_conditions: int
    n_plates: int
    makespan_s: float
    sequential_s: float
    best_true: float
    tasks: list = field(default_factory=list)
    placed: dict = field(default_factory=dict)


@dataclass
class Campaign:
    strategy: str
    X: np.ndarray
    y: np.ndarray
    rounds: list
    optimum: float

    @property
    def regret_by_round(self):
        return [self.optimum - r.best_true for r in self.rounds]

    @property
    def lab_hours(self):
        return sum(r.makespan_s for r in self.rounds) / 3600


def build_plates(conditions, round_index: int) -> list:
    """One plate per distinct temperature: the incubator sets temperature per plate."""
    plates = []
    for t in sorted({float(c[2]) for c in conditions}):
        group = [c for c in conditions if float(c[2]) == t]
        steps, wells = [], {}
        for well, (e, s, _) in zip(WELLS, group):
            wells[well] = (e, s, t)
            steps += [Dispense("enzyme", well, float(e)), Dispense("substrate", well, float(s)),
                      Dispense("buffer", well, REACTION_UL - float(e) - float(s))]
        steps += [Incubate(INCUBATION_MIN, t), Read(tuple(wells))]
        p = Protocol(f"r{round_index}_{t:.0f}C", steps)
        p.validate()
        plates.append(Plate(p.name, p, wells))
    return plates


def plate_tasks(plates) -> list:
    tasks = []
    for p in plates:
        tasks += [Task(f"{p.name}:dispense", "liquid_handler", p.protocol.n_dispenses * LiquidHandler.seconds_per_dispense),
                  Task(f"{p.name}:incubate", "incubator", p.protocol.incubation.minutes * 60, (f"{p.name}:dispense",)),
                  Task(f"{p.name}:read", "reader", PlateReader.seconds_per_read, (f"{p.name}:incubate",))]
    return tasks


def run_campaign(strategy="bo", rounds=8, batch=4, init=8, seed=0, store: Store | None = None) -> Campaign:
    if strategy not in ("bo", "random"):
        raise ValueError("strategy must be 'bo' or 'random'")
    r_opt, r_lab = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    space = DesignSpace()
    chooser = BayesianOptimizer(space) if strategy == "bo" else RandomSearch(space)
    lh, reader = LiquidHandler(r_lab), PlateReader(r_lab)
    X, y, logs = np.empty((0, 3)), np.empty(0), []
    name = f"{strategy}-{seed}"
    for r in range(rounds + 1):
        if r == 0:
            cond = RandomSearch(space).propose(X, y, init, r_opt)
        else:
            cond = chooser.propose(X, y, batch, r_opt)
        plates = build_plates(cond, r)
        tasks = plate_tasks(plates)
        placed = schedule(tasks, CAPACITY)
        for p in plates:
            readings = execute(p.protocol, lh, reader)
            for w, cnd in p.wells.items():
                X, y = np.vstack([X, cnd]), np.append(y, readings[w])
                if store:
                    store.add(name, r, p.name, w, cnd, readings[w])
        logs.append(RoundLog(r, len(cond), len(plates), makespan(placed), sequential_time(tasks),
                             float(space.true_yield(X).max()), tasks, placed))
    return Campaign(strategy, X, y, logs, space.optimum)
