"""Command line: python -m selflab run|compare"""
from __future__ import annotations
import argparse
import numpy as np
from .campaign import run_campaign
from .store import Store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="selflab", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one campaign")
    r.add_argument("--strategy", choices=["bo", "random"], default="bo")
    r.add_argument("--rounds", type=int, default=8)
    r.add_argument("--batch", type=int, default=4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--db", default=":memory:", help="SQLite file for results")
    c = sub.add_parser("compare", help="Bayesian optimization vs random search over seeds")
    c.add_argument("--seeds", type=int, default=5)
    c.add_argument("--rounds", type=int, default=8)
    a = ap.parse_args(argv)

    if a.cmd == "run":
        store = Store(a.db)
        camp = run_campaign(a.strategy, a.rounds, a.batch, seed=a.seed, store=store)
        print(f"{'round':>5} {'plates':>6} {'makespan_min':>12} {'sequential_min':>14} {'regret':>8}")
        for rd, reg in zip(camp.rounds, camp.regret_by_round):
            print(f"{rd.index:>5} {rd.n_plates:>6} {rd.makespan_s/60:>12.1f} {rd.sequential_s/60:>14.1f} {reg:>8.4f}")
        e, s, t, sig = store.best(f"{a.strategy}-{a.seed}")
        print(f"best reading {sig:.3f} at enzyme={e:.1f} uL, substrate={s:.1f} uL, {t:.0f} C "
              f"({store.count()} experiments, {camp.lab_hours:.1f} lab hours, optimum {camp.optimum:.3f})")
    else:
        for strat in ("bo", "random"):
            reg = [run_campaign(strat, a.rounds, seed=s).regret_by_round[-1] for s in range(a.seeds)]
            print(f"{strat:>6}: final regret {np.mean(reg):.4f} +/- {np.std(reg):.4f} over {a.seeds} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
