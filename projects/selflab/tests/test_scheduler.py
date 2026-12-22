import pytest
from selflab.campaign import CAPACITY, build_plates, plate_tasks
from selflab.scheduler import Task, makespan, schedule, sequential_time
import numpy as np


def test_dependencies_and_capacity_hold():
    rng = np.random.default_rng(1)
    cond = np.column_stack([rng.uniform(1, 40, 12), rng.uniform(5, 50, 12), rng.choice([31., 35., 39., 43., 47.], 12)])
    tasks = plate_tasks(build_plates(cond, 0))
    placed = schedule(tasks, CAPACITY)
    for t in tasks:
        for d in t.deps:
            assert placed[d][1] <= placed[t.id][0]
    for res, cap in CAPACITY.items():
        spans = [placed[t.id] for t in tasks if t.resource == res]
        for s, _ in spans:
            assert sum(a <= s < b for a, b in spans) <= cap
    assert makespan(placed) <= sequential_time(tasks)


def test_serial_resource():
    tasks = [Task("a", "r", 5), Task("b", "r", 5)]
    p = schedule(tasks, {"r": 1})
    assert makespan(p) == 10
    assert makespan(schedule(tasks, {"r": 2})) == 5


def test_errors():
    with pytest.raises(ValueError, match="cycle"):
        schedule([Task("a", "r", 1, ("b",)), Task("b", "r", 1, ("a",))], {"r": 1})
    with pytest.raises(ValueError, match="unknown"):
        schedule([Task("a", "r", 1, ("zzz",))], {"r": 1})
