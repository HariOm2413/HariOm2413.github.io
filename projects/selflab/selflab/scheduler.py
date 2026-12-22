"""Resource-constrained list scheduling (critical-path priority).

Tasks need one slot of a named resource (liquid handler, incubator, reader) for a
fixed duration and may depend on other tasks. Resources have integer capacity."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    id: str
    resource: str
    duration: float
    deps: tuple = ()


def _concurrency_ok(intervals, capacity, start, end):
    points = [start] + [s for s, _ in intervals if start < s < end]
    return all(sum(s <= p < e for s, e in intervals) < capacity for p in points)


def _earliest(intervals, capacity, ready, duration):
    for c in sorted({ready} | {e for _, e in intervals if e > ready}):
        if _concurrency_ok(intervals, capacity, c, c + duration):
            return c
    raise AssertionError("unreachable: the latest interval end always fits")


def schedule(tasks, capacity: dict) -> dict:
    by_id = {t.id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("duplicate task ids")
    succ = {t.id: [] for t in tasks}
    for t in tasks:
        if t.resource not in capacity:
            raise ValueError(f"unknown resource {t.resource!r}")
        for d in t.deps:
            if d not in by_id:
                raise ValueError(f"task {t.id} depends on unknown task {d}")
            succ[d].append(t.id)

    rank: dict = {}

    def get_rank(i, stack=()):
        if i in stack:
            raise ValueError("dependency cycle")
        if i not in rank:
            rank[i] = by_id[i].duration + max((get_rank(j, stack + (i,)) for j in succ[i]), default=0.0)
        return rank[i]

    for i in by_id:
        get_rank(i)

    placed: dict = {}
    busy = {r: [] for r in capacity}
    remaining = set(by_id)
    while remaining:
        ready = [by_id[i] for i in remaining if all(d in placed for d in by_id[i].deps)]
        t = min(ready, key=lambda t: (-rank[t.id], t.id))
        r0 = max((placed[d][1] for d in t.deps), default=0.0)
        start = _earliest(busy[t.resource], capacity[t.resource], r0, t.duration)
        placed[t.id] = (start, start + t.duration)
        busy[t.resource].append(placed[t.id])
        remaining.remove(t.id)
    return placed


def makespan(placed: dict) -> float:
    return max(e for _, e in placed.values())


def sequential_time(tasks) -> float:
    return sum(t.duration for t in tasks)
