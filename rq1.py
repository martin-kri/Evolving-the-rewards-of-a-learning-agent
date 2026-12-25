"""RQ1: do the three algorithms find equally good reward schemes, and how good are they?

The score during evolution is too optimistic, because the winner is the best of 5000 schemes on the
same 5 seeds. So we train every winner again on 200 new seeds, on the training maze.

    python rq1.py run          # 18,400 trainings, about 3 minutes on 2 cores -> results/new/
    python rq1.py report       # tables and tests from the stored results/rq1_retest.csv
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import mannwhitneyu, sem

from common import ALGOS, holm, load_winners, run_jobs
from evolve import GENES, GRID, PENALTY, cell_of
from gridmaze import TRAIN_MAZE, get_maze
from qlearning import train
from rewards import HAND_MADE, TUNED

MAZE = get_maze(TRAIN_MAZE)
FOLDER, RUNS = "results/evolution_runs_30-59", range(30, 60)
SEEDS = range(30000, 30200)                    # never used before
FIELDS = ["scheme", "seed", "learned", "n90"]


def _job(job):
    name, seed, scheme = job
    n = train(MAZE, scheme, seed, stop_at_90=True)["episodes_to_90"]
    return name, seed, n is not None, PENALTY if n is None else n


def jobs(quick):
    schemes = {s.name: s for s in (HAND_MADE, TUNED)} | load_winners(FOLDER, RUNS)
    return [(name, seed, s) for name, s in schemes.items() for seed in (SEEDS[:4] if quick else SEEDS)]


def report(path):
    n90 = {}                                   # scheme -> episodes for every seed
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n90.setdefault(r["scheme"], []).append(int(r["n90"]))

    print("Episodes to 90% success. Hand-made schemes: mean +- standard error over the seeds")
    for s in (HAND_MADE, TUNED):
        print(f"  {s.name:10s} {np.mean(n90[s.name]):6.1f} +- {sem(n90[s.name]):.1f}")

    print("\nWinners: one value per run (mean over the seeds), then mean +- standard error over the runs")
    runs = {a: [np.mean(n90[f"{a}{i}"]) for i in RUNS] for a in ALGOS.values()}
    for a, x in runs.items():
        print(f"  {a:10s} {np.mean(x):6.1f} +- {sem(x):.1f}   median {np.median(x):.1f}")
    everyone = sum(runs.values(), [])
    print(f"  all        {np.mean(everyone):6.1f} +- {sem(everyone):.1f}   median {np.median(everyone):.1f}"
          f"   slowest {max(everyone):.1f}")

    print("\nTable I: median parameters of the winners, and their mean score during evolution")
    winners = load_winners(FOLDER, RUNS)
    for algo, a in ALGOS.items():
        schemes = [winners[f"{a}{i}"] for i in RUNS]
        medians = [f"{gene} {np.median([getattr(s, gene) for s in schemes]):.2f}" for gene in GENES]
        scores = [json.load(open(f"{FOLDER}/{algo}_run{i}.json"))["best"]["fitness"] for i in RUNS]
        print(f"  {a:3s} {', '.join(medians)}   score {np.mean(scores):.1f}")
    traps = [s.trap for s in winners.values()]
    print(f"  trap penalties of all winners: from {max(traps):.1f} to {min(traps):.1f}")

    print("\nDo the algorithms differ? Mann-Whitney test, Holm correction over the three pairs")
    pairs = [("DE", "ME"), ("DE", "RS"), ("ME", "RS")]
    ps = [mannwhitneyu(runs[a], runs[b]).pvalue for a, b in pairs]
    for (a, b), p, p_holm in zip(pairs, ps, holm(ps)):
        print(f"  {a} vs {b}   p = {p:.3f}   Holm p = {p_holm:.3f}")

    print("\nThe map (fitness during evolution). QD score = sum of (1000 - fitness) over the filled cells")
    cells, qd = {}, {}
    for algo in ("mapelites", "random"):
        maps = [json.load(open(f"{FOLDER}/{algo}_run{i}.json"))["archive"] for i in RUNS]
        cells[algo] = [len(m) for m in maps]
        qd[algo] = [sum(PENALTY - e["fitness"] for e in m) for m in maps]
        print(f"  {ALGOS[algo]}   filled cells {np.mean(cells[algo]):.1f} +- {sem(cells[algo]):.1f}"
              f"   QD score {np.mean(qd[algo]):.0f} +- {sem(qd[algo]):.0f}")
    print(f"  every ME run above every RS run: {min(qd['mapelites']) > max(qd['random'])}")
    for name, x in (("filled cells", cells), ("QD score", qd)):
        print(f"  ME vs RS, {name}: Mann-Whitney p = {mannwhitneyu(x['mapelites'], x['random']).pvalue:.2g}")

    # What the maps of MAP-Elites show: best score per column (delay), and per row in the first column.
    grids = np.full((len(RUNS), *GRID), np.nan)             # one map per run, empty cells stay nan
    for grid, i in zip(grids, RUNS):
        for e in json.load(open(f"{FOLDER}/mapelites_run{i}.json"))["archive"]:
            grid[tuple(e["cell"])] = e["fitness"]
    best = np.nanmin(grids[:, :, :9], axis=1)               # the last column (27-30 steps) is always empty
    print("  best score with a mean delay of 0-3, 3-6, ... 24-27 steps:", np.mean(best, axis=0).round().astype(int))
    print(f"  3-6 steps against 0-3 steps: {min(best[:, 1] / best[:, 0]):.2f} times the episodes or more in every run")
    print("  delay 0-3 steps, median score with 0-10%, 10-20%, ... punishment:",
          np.nanmedian(grids[:, :, 0], axis=0).round().astype(int))

    populations = [json.load(open(f"{FOLDER}/de_run{i}.json"))["population"] for i in RUNS]
    print(f"  DE, final population: {np.mean([len({cell_of(e) for e in p}) for p in populations]):.1f} cells")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "report"])
    ap.add_argument("--file", help="CSV file, if not the default one")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true", help="4 seeds only, to try the code")
    a = ap.parse_args()
    if a.what == "run":
        run_jobs(_job, jobs(a.quick), FIELDS, a.file or "results/new/rq1_retest.csv", a.workers)
    else:
        report(a.file or "results/rq1_retest.csv")
