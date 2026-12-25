"""Run ONE search run (MAP-Elites, DE or random search) and save it to one JSON file.

    python run_evolution.py --algo mapelites --run 0 --budget 150      # try the code, about 1 min
    python run_evolution.py --algo de --run 0                          # full run (5000 evaluations)

One run = one algorithm + one run seed, so many runs can go in parallel (hpc/evolution.pbs).
Use Python 3.11: from 3.12 on, sum() rounds differently, which changes the 90% test of a few agents
(see qlearning.py) and so the course of a run. The run file stores the Python version for this reason.
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import time

import evolve
from gridmaze import TRAIN_MAZE, get_maze

MAZE = get_maze(TRAIN_MAZE)


def _eval_one(x):
    return evolve.evaluate(x, MAZE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["mapelites", "de", "random"], required=True)
    p.add_argument("--run", type=int, default=0, help="run seed (0, 1, 2, ...)")
    p.add_argument("--budget", type=int, default=5000, help="fitness evaluations (same for all algorithms)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="results/new/evolution")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.algo}_run{a.run}.json")
    t0 = time.time()
    improvements, used = [], 0                     # every new best: (evaluations used, fitness, genome)
    with mp.Pool(a.workers) as pool:
        def evaluate_batch(genomes):
            nonlocal used
            evs = pool.map(_eval_one, genomes)
            for ev in evs:
                used += 1
                if not improvements or ev["fitness"] < improvements[-1][1]:
                    improvements.append((used, ev["fitness"], ev["genome"]))
            print(f"[{time.time() - t0:5.0f}s] {a.algo} run {a.run}: {used}/{a.budget} evaluations, "
                  f"best {improvements[-1][1]:.1f}", flush=True)
            return evs

        if a.algo == "de":
            best, pop, history = evolve.differential_evolution(evaluate_batch, a.budget, seed=a.run)
            result = dict(population=pop)
        else:
            search = evolve.map_elites if a.algo == "mapelites" else evolve.random_search
            best, archive, history = search(evaluate_batch, a.budget, seed=a.run)
            result = dict(archive=[dict(cell=list(c), **ev) for c, ev in archive.items()])

    result.update(algo=a.algo, run=a.run, budget=a.budget, maze=TRAIN_MAZE,
                  bounds=evolve.BOUNDS, python=platform.python_version(),
                  best=best, best_scheme=vars(evolve.decode(best["genome"])),
                  history=history, improvements=improvements, seconds=round(time.time() - t0))
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print(f"saved {path}  best fitness {best['fitness']:.1f}  scheme {result['best_scheme']}")


if __name__ == "__main__":
    main()
