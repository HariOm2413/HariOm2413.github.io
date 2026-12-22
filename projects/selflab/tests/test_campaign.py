import numpy as np
from selflab.campaign import run_campaign
from selflab.devices import LiquidHandler
from selflab.store import Store


def test_deterministic():
    a = run_campaign("random", rounds=2, seed=3)
    b = run_campaign("random", rounds=2, seed=3)
    assert np.allclose(a.y, b.y)


def test_budget_and_store():
    s = Store()
    c = run_campaign("random", rounds=2, batch=4, init=8, seed=0, store=s)
    assert len(c.y) == s.count() == 8 + 2 * 4


def test_no_repeated_conditions():
    c = run_campaign("bo", rounds=2, seed=1)
    assert len({tuple(x) for x in c.X}) == len(c.X)


def test_bo_beats_random():
    bo = np.mean([run_campaign("bo", rounds=6, seed=s).regret_by_round[-1] for s in range(4)])
    rnd = np.mean([run_campaign("random", rounds=6, seed=s).regret_by_round[-1] for s in range(4)])
    assert bo < rnd


def test_small_volumes_are_less_accurate():
    lh = LiquidHandler(np.random.default_rng(0))
    rel = lambda v: np.std([lh.dispense(v) / v for _ in range(4000)])
    assert rel(1.0) > 3 * rel(50.0)
