"""Shared parts of the test scripts: the winners of the evolution runs, a parallel run that can
be continued after a stop, and the Holm correction."""
import csv
import json
import multiprocessing as mp
import os

import evolve

ALGOS = {"de": "DE", "mapelites": "ME", "random": "RS"}      # short names in the result files


def load_winners(folder, runs):
    """The best scheme of every run, as a dict name -> RewardScheme, for example "DE30"."""
    winners = {}
    for algo, short in ALGOS.items():
        for run in runs:
            with open(f"{folder}/{algo}_run{run}.json") as f:
                winners[f"{short}{run}"] = evolve.decode(json.load(f)["best"]["genome"])
    return winners


def run_jobs(fn, jobs, fields, path, workers):
    """Run fn(job) for every job in parallel and write one CSV row per job.

    A job is (key ..., scheme) and its row starts with the same key. Rows that are already in the
    file are not computed again, so a stopped run can simply be started again. Only the last row is
    done again, because it can be half written.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = list(csv.reader(f))[1:-1]            # without the header and the last row
    n = len(jobs[0]) - 1                                # length of the key
    done = {tuple(r[:n]) for r in rows}
    todo = [j for j in jobs if tuple(map(str, j[:n])) not in done]
    print(f"{path}: {len(jobs)} training runs, {len(rows)} already done", flush=True)
    with open(path, "w", newline="", buffering=1) as f:     # buffering=1: every row goes to the disk at once
        w = csv.writer(f)
        w.writerows([fields] + rows)
        with mp.Pool(workers) as pool:
            for i, row in enumerate(pool.imap(fn, todo, chunksize=4), 1):
                w.writerow(row)
                if i % 1000 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}", flush=True)


def holm(ps):
    """Holm correction: the smallest of m p-values is multiplied by m, the next one by m - 1, and so on.
    A corrected value is never smaller than the one before it, and never above 1."""
    order, adj, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj
