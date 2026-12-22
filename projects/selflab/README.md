# selflab: a simulated self-driving laboratory

A closed-loop system that chooses assay conditions, compiles them into robot
protocols, schedules the instruments, runs the experiments and learns from the results.
Everything is simulated (no real instrument or lab data), but the software structure
mirrors real lab-automation stacks.

```
optimizer.py   propose conditions (Gaussian process expected improvement, or random)
campaign.py    group by plate temperature -> build protocols -> loop over rounds
protocol.py    Dispense / Incubate / Read steps + validation (volumes, wells, ordering)
scheduler.py   list scheduling with resource capacities and critical-path priority
executor.py    run protocols on simulated instruments
devices.py     liquid handler (volume-dependent error), plate reader (noise)
assay.py       hidden ground truth (enzyme, substrate inhibition, temperature optimum)
store.py       SQLite result store
cli.py         `python -m selflab run | compare`
```

## Run
    pip install -r requirements.txt
    python -m selflab run --strategy bo --seed 0
    python -m selflab compare --seeds 10
    python -m pytest

## Results (10 seeds, 40 experiments each)
- Bayesian optimization reached within 0.01 of the best possible yield in all 10 seeds
  (median 24 experiments); random search did so in none.
- Scheduling the first round's five plates across two incubators took 92 min instead of
  155 min one-at-a-time (1.8x).

## Design notes and limits
- Temperature is a per-plate setting, so each batch splits into one plate per temperature.
  The optimizer does not yet account for this cost; batching by temperature is the obvious next step.
- The design space is a 1,000-point grid and the assay is smooth, so the problem is easier than
  a real one. Results show the method works in the loop, not that it would on a real assay.
- Scheduling is a greedy heuristic, not an optimal solver.
