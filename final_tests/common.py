"""Shared parts of the two final tests (plan: final_tests/README.md)."""
import csv
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "scaling")):
    if p not in sys.path:
        sys.path.insert(0, p)

from rewards import RewardScheme  # noqa: E402

MAIN_RUNS = os.path.join(ROOT, "results/2026-12-03_hpc30")
B1 = RewardScheme("B1", trap=-5, wall=-1, progress=0.1)                       # hand-made
TUNED = RewardScheme("tunedB1", trap=-5, wall=-1, step=-0.5, progress=0.8)    # tuned hand-made (13 Dec)


def holm(ps):
    order, adj, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def run_jobs(fn, jobs, key_fields, path, workers):
    """Run fn(job) -> dict for every job and append the rows to a CSV file. Rows already in the file are
    not computed again, so a stopped job can simply be submitted again. A job starts with its key."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        if rows:
            head, good = rows[0], [r for r in rows[1:] if len(r) == len(rows[0])]
            if len(good) < len(rows) - 1:                       # a half-written last line after a stop
                with open(path, "w", newline="") as f:
                    csv.writer(f).writerows([head] + good)
            idx = [head.index(k) for k in key_fields]
            done = {tuple(r[i] for i in idx) for r in good}
    n = len(key_fields)
    todo = [j for j in jobs if tuple(map(str, j[:n])) not in done]
    print(f"{path}: {len(jobs)} training runs, {len(jobs) - len(todo)} already done, {workers} workers", flush=True)
    t0 = time.time()
    with open(path, "a", newline="") as f, mp.Pool(workers) as pool:
        w = None
        for i, row in enumerate(pool.imap_unordered(fn, todo, chunksize=4), 1):
            if w is None:
                w = csv.DictWriter(f, list(row))
                if not done and f.tell() == 0:
                    w.writeheader()
            w.writerow(row)
            if i % 200 == 0:
                f.flush()
            if i % max(1, len(todo) // 20) == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    print("complete", flush=True)
