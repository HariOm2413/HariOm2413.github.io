"""Figures for the README and portfolio: python -m selflab.report [outdir]"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .campaign import CAPACITY, run_campaign


def gantt(camp, ax):
    log = camp.rounds[0]
    lanes, slot_free = [], {r: [0.0] * c for r, c in CAPACITY.items()}
    for t in sorted(log.tasks, key=lambda t: log.placed[t.id][0]):
        s, e = log.placed[t.id]
        i = next(k for k, free in enumerate(slot_free[t.resource]) if free <= s + 1e-9)
        slot_free[t.resource][i] = e
        lanes.append((f"{t.resource.replace('_', ' ')} {i + 1}" if CAPACITY[t.resource] > 1 else t.resource.replace("_", " "),
                      s, e, t.id.split(":")[0]))
    names = sorted({l[0] for l in lanes}, key=lambda n: ("liquid" not in n, "incubator" not in n, n))
    colors = plt.cm.tab10(np.arange(10))
    plates = sorted({l[3] for l in lanes})
    for lane, s, e, plate in lanes:
        ax.barh(names.index(lane), (e - s) / 60, left=s / 60, color=colors[plates.index(plate)], edgecolor="k", lw=.5)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Minutes")
    ax.set_title(f"Robot schedule, round 0: {log.makespan_s / 60:.0f} min vs {log.sequential_s / 60:.0f} min one-at-a-time\n(color = plate)")


def main(out="../../assets", seeds=10, rounds=8):
    out = Path(out)
    runs = {s: [run_campaign(s, rounds, seed=k) for k in range(seeds)] for s in ("bo", "random")}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    gantt(runs["bo"][0], ax)
    fig.savefig(out / "selflab_schedule.png", dpi=140, bbox_inches="tight")
    fig, ax = plt.subplots(figsize=(6, 4))
    n = 8 + 4 * np.arange(rounds + 1)
    for s, label in (("bo", "Bayesian optimization"), ("random", "random search")):
        r = np.array([c.regret_by_round for c in runs[s]])
        ax.plot(n, r.mean(0), marker="o", label=label)
        ax.fill_between(n, np.maximum(r.mean(0) - r.std(0), 0), r.mean(0) + r.std(0), alpha=.2)
    ax.set(xlabel="Experiments run", ylabel="Regret (optimal minus best found yield)",
           title=f"Mean ± SD over {seeds} seeds")
    ax.legend()
    fig.savefig(out / "selflab_convergence.png", dpi=140, bbox_inches="tight")
    for s in runs:
        hit = [next((n[i] for i, g in enumerate(c.regret_by_round) if g < .01), None) for c in runs[s]]
        reached = [h for h in hit if h]
        print(s, f"reached regret<0.01 in {len(reached)}/{seeds} seeds; median experiments {np.median(reached) if reached else 'n/a'}")
    sp = np.mean([c.rounds[0].sequential_s / c.rounds[0].makespan_s for c in runs["bo"]])
    print(f"round-0 scheduling speedup vs sequential: {sp:.2f}x")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["../../assets"]))
