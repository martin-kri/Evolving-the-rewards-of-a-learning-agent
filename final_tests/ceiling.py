"""Final test for RQ1: how close do the algorithms come to the best reward schemes we know?
Plan, hypotheses and predictions: final_tests/README.md. Needs the 90 new evolution runs 30-59.

    python final_tests/ceiling.py run --workers 32              fresh-seed training runs (cluster)
    python final_tests/ceiling.py run --quick --workers 2       code test on 2 runs of the main experiment
    python final_tests/ceiling.py report                        test and tables (needs scipy)
"""
import argparse
import csv
import functools
import glob
import json
import os

from common import B1, HERE, MAIN_RUNS, ROOT, TUNED, holm, run_jobs

import evolve
from gridmaze import get_maze
from qlearning import train
from rewards import RewardScheme

ALGOS = {"de": "DE", "mapelites": "MAP-Elites", "random": "Random search"}
BUDGETS = [100, 250, 500, 1000, 2500, 5000]
LIMIT = 15.0                                              # hypothesis: median gap below this (episodes)


@functools.lru_cache(maxsize=None)
def maze():
    return get_maze("dyna_9x6_3traps")


def _job(job):
    name, seed, s = job
    n = train(maze(), s, seed, stop_at_90=True)["episodes_to_90"]
    return dict(scheme=name, seed=seed, learned=n is not None, n90=n or 1000)


def load_runs(folder):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "*_run*.json")))]


def best_at(run, budget):
    """Index of the scheme that was the best after `budget` evaluations."""
    return max(i for i, (used, _, _) in enumerate(run["improvements"]) if used <= budget)


def jobs(runs, quick):
    seeds = range(30000, 30000 + (4 if quick else 200))
    ref = json.load(open(os.path.join(HERE, "reference_schemes.json")))["schemes"]
    sch = [("B1", B1), ("tunedB1", TUNED)] + [(f"ref{i}", RewardScheme(f"ref{i}", **g)) for i, g in enumerate(ref)]
    sch += [(f"{r['algo']}|{r['run']}|winner", evolve.decode_run(r)) for r in runs]
    out = [(n, s, x) for n, x in sch for s in seeds]
    for r in runs:                                        # the best-so-far schemes at smaller budgets
        if "improvements" in r:
            for i in sorted({best_at(r, b) for b in BUDGETS[:-1]}):
                x = evolve.decode_run(r, r["improvements"][i][2])
                out += [(f"{r['algo']}|{r['run']}|{i}", s, x) for s in seeds[:40]]
    return out


def report(path, runs):
    import numpy as np
    from scipy.stats import mannwhitneyu
    val = {}
    for r in csv.DictReader(open(path)):
        val.setdefault(r["scheme"], {})[int(r["seed"])] = float(r["n90"])
    seeds = sorted(val["B1"]); S = len(seeds)
    arr = lambda n: np.array([val[n][s] for s in seeds])
    ref = np.array([arr(f"ref{i}") for i in range(5)]); b1, tb = arr("B1"), arr("tunedB1")
    W = {a: np.array([arr(f"{a}|{r['run']}|winner") for r in runs if r["algo"] == a]) for a in ALGOS}
    n = {a: len(W[a]) for a in ALGOS}
    print(f"runs per algorithm {n}, {S} fresh seeds per scheme" + ("" if set(n.values()) == {30} and S == 200 else "   !! INCOMPLETE or test data"))
    rng = np.random.default_rng(1)

    def stats(j, idx):
        r = ref[:, j].mean(); w = {a: W[a][idx[a]][:, j].mean(1) for a in ALGOS}
        al = np.concatenate(list(w.values())); g = np.median(al) - r
        return [r, b1[j].mean() - r, tb[j].mean() - r, g, 100 * (1 - g / (b1[j].mean() - r))] + [np.median(w[a]) - r for a in ALGOS]

    point = stats(np.arange(S), {a: np.arange(n[a]) for a in ALGOS})
    bs = np.array([stats(rng.integers(0, S, S), {a: rng.integers(0, n[a], n[a]) for a in ALGOS}) for _ in range(5000)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    names = ["reference level (mean of the 5 best known schemes)", "gap of B1", "gap of tuned B1", "gap of the median winner (MAIN)",
             "share of B1's gap closed by the median winner (%)"] + [f"gap of the median {ALGOS[a]} winner" for a in ALGOS]
    print("\nEpisodes to 90% success; gaps to the reference level; 95% bootstrap intervals over runs (within algorithm) and seeds")
    for x, q, l, h in zip(names, point, lo, hi):
        print(f"  {x:52s} {q:7.1f}  [{l:.1f}, {h:.1f}]")
    print(f"\nMAIN: upper limit of the median winner's gap {hi[3]:.1f} {'<' if hi[3] < LIMIT else '>='} {LIMIT:.0f} episodes -> "
          f"{'CONFIRMED' if hi[3] < LIMIT else 'NOT confirmed'}")
    print("\nSECONDARY: algorithms compared (one value per run, two-sided Mann-Whitney U, Holm over 3; A12 = P(first is faster))")
    pairs = [("de", "mapelites"), ("de", "random"), ("mapelites", "random")]
    M = {a: W[a].mean(1) for a in ALGOS}; ps = [mannwhitneyu(M[a], M[b]).pvalue for a, b in pairs]
    for (a, b), p, ph in zip(pairs, ps, holm(ps)):
        A = np.mean([(x < y) + .5 * (x == y) for x in M[a] for y in M[b]])
        print(f"  {ALGOS[a]:13s} {np.median(M[a]):6.1f}  vs {ALGOS[b]:13s} {np.median(M[b]):6.1f}   A12={A:.2f}  p={p:.3g}  Holm p={ph:.3g}")
    if all("improvements" in r for r in runs):
        print("\nSECONDARY: best scheme after N evaluations, median over runs: training score -> fresh seeds (40)")
        for b in BUDGETS:
            line = []
            for a in ALGOS:
                rr = [r for r in runs if r["algo"] == a]
                i = [best_at(r, b) for r in rr]
                fr = [np.mean([v for s, v in val[f"{a}|{r['run']}|{q if b < 5000 else 'winner'}"].items() if s < 30040]) for r, q in zip(rr, i)]
                line.append(f"{ALGOS[a]} {np.median([r['improvements'][q][1] for r, q in zip(rr, i)]):5.1f} -> {np.median(fr):5.1f}")
            print(f"  {b:5d}:  " + "   ".join(line))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "report", "count"])
    ap.add_argument("--runs", default=None, help="folder with the evolution runs (default results/final_rq1/evolution)")
    ap.add_argument("--out", default=None, help="CSV file (default results/final_rq1/ceiling.csv)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    folder = a.runs or (os.path.join(MAIN_RUNS, "evolution") if a.quick else os.path.join(ROOT, "results/final_rq1/evolution"))
    out = a.out or os.path.join(ROOT, "results", "final_quick" if a.quick else "final_rq1", "ceiling.csv")
    runs = load_runs(folder)
    if a.quick and not a.runs:
        runs = [r for r in runs if r["run"] in (0, 1)]
    if not a.quick and a.what == "run" and len(runs) != 90:
        raise SystemExit(f"!! {len(runs)} of 90 runs in {folder}: finish the evolution runs first")
    if a.what == "run":
        run_jobs(_job, jobs(runs, a.quick), ["scheme", "seed"], out, a.workers)
    elif a.what == "count":
        print(len(jobs(runs, a.quick)), "training runs")
    else:
        report(out, runs)
