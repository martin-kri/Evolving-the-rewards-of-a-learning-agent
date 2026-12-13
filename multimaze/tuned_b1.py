"""Tuned B1: the hand-made scheme B1 with its progress weight and step cost chosen by a grid search
on a training set, then tested exactly like an evolved winner (multi-maze plan, secondary 8).

B1 is goal +10, trap -5, wall -1, progress 0.1, no step cost, immediate feedback, the same for every
maze. A person who tunes it would try other progress weights and step costs on the training maze;
this script does that systematically, so the evolved winners can be compared with a fair
hand-tuned baseline (RQ1) and so every multi-maze condition gets its own tuned B1.

    python multimaze/tuned_b1.py --sets single A S B --workers 32         grid, pick, tests
    python multimaze/tuned_b1.py --report                                  compare with the winners
    python multimaze/tuned_b1.py --report --out results/2026-12-13_tuned_b1 --conditions-dir results/2026-12-13_multimaze
    python multimaze/tuned_b1.py --sets single --quick --workers 2         test the code (minutes)

1. Grid: progress 0, 0.1, ..., 1.0 x step 0, -0.1, ..., -1.0 (121 schemes; trap -5, wall -1,
   delay 0 as in B1), scored with the evolution fitness of each training set (same mazes, seeds,
   episodes and --combine mean as in the runs). The grid contains B1 itself (0.1, 0).
2. Pick: the lowest fitness per set; ties go to the smallest change from B1.
3. Tests, as for the winners: fresh seeds 1000-1029 on the re-evaluation mazes plus the five
   training mazes of set A (500 episodes, 1000 = never), and the 3x and 4x copies with seeds
   8000-8019 and 500 x size episodes (as scaling/archive_pick.py). B1 itself is re-tested on the
   training maze as a check: it must give exactly the numbers of the main experiment.
Outputs in --out (default results/tuned_b1): grid.csv, picks.csv, reevaluation.csv, test.csv.
"""
import argparse
import csv
import multiprocessing as mp
import os
import statistics as st
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE, os.path.join(ROOT, "scaling")):
    if p not in sys.path:
        sys.path.insert(0, p)

import training_sets  # noqa: E402
from rewards import RewardScheme  # noqa: E402

TRAIN_A = ["train_6x6", "train_8x6", "train_8x8", "train_10x8", "train_12x8"]
GRID_PROGRESS = [round(0.1 * i, 10) for i in range(11)]
GRID_STEP = [round(-0.1 * i, 10) for i in range(11)]
B1 = dict(goal=10.0, trap=-5.0, wall=-1.0, delay=0)
TEST_SEEDS = range(8000, 8020)                     # as scaling/archive_pick.py
FRESH_SEEDS = range(1000, 1030)                    # as reevaluate.py


def scheme(progress, step, name=None):
    return RewardScheme(name or f"tunedB1_p{progress:g}_s{step:g}", progress=progress, step=step, **B1)


# ---------------------------------------------------------------- jobs (one training run each)
def _grid_job(job):
    set_name, progress, step, maze, episodes, seed, quick = job
    eps = 150 if quick else episodes
    r = training_sets.train(training_sets._maze(maze), scheme(progress, step), seed, episodes=eps)
    ok = r["episodes_to_90"] is not None
    return set_name, progress, step, maze, seed, (r["episodes_to_90"] if ok else 2 * eps) * training_sets.BASE_EPISODES / eps, ok


def _reeval_job(job):
    import reevaluate
    return reevaluate._job(job)


def _test_job(job):
    import archive_pick
    return archive_pick._job(job)


def run(pool, fn, jobs, label):
    t0, out = time.time(), []
    for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
        out.append(r)
        if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
            print(f"  {label}: {i}/{len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- grid, pick, tests
def search_and_test(args):
    os.makedirs(args.out, exist_ok=True)
    pool = mp.Pool(args.workers)

    jobs = [(s, p, q, m, e, seed, args.quick) for s in args.sets for p in GRID_PROGRESS for q in GRID_STEP
            for m, e, seeds in training_sets.entries_of(s) for seed in seeds]
    print(f"grid: {len(GRID_PROGRESS) * len(GRID_STEP)} schemes x {len(args.sets)} sets = {len(jobs)} training runs")
    per = defaultdict(lambda: defaultdict(list))
    learned = defaultdict(int)
    for s, p, q, m, seed, n, ok in run(pool, _grid_job, jobs, "grid"):
        per[(s, p, q)][m].append((seed, n))
        learned[(s, p, q)] += ok
    grid = []
    for (s, p, q), pm in per.items():
        # same order of runs as in the evolution (entries, then seeds), so the mean is identical
        pm = {m: [n for _, n in sorted(pm[m])] for m, _, _ in training_sets.entries_of(s)}
        grid.append(dict(set=s, progress=p, step=q, fitness=training_sets.combine_fitness(pm, "mean"),
                         learned=learned[(s, p, q)], runs=sum(len(v) for v in pm.values())))
    grid.sort(key=lambda r: (r["set"], r["progress"], r["step"]))
    write(os.path.join(args.out, "grid.csv"), grid)

    picks = []
    for s in args.sets:
        rows = [r for r in grid if r["set"] == s]
        best = min(rows, key=lambda r: (r["fitness"], abs(r["progress"] - 0.1) + abs(r["step"])))
        b1 = next(r for r in rows if r["progress"] == 0.1 and r["step"] == 0.0)
        picks.append(dict(set=s, progress=best["progress"], step=best["step"], fitness=best["fitness"],
                          b1_fitness=b1["fitness"]))
        print(f"  {s:6s}: tuned B1 = progress {best['progress']:g}, step {best['step']:g}, training fitness "
              f"{best['fitness']:.1f}  (B1: {b1['fitness']:.1f})")
    write(os.path.join(args.out, "picks.csv"), picks)

    # tests: every pick (and B1 on the training maze as a check)
    import reevaluate
    eps = 150 if args.quick else 500
    seeds = list(FRESH_SEEDS)[:2] if args.quick else list(FRESH_SEEDS)
    mazes = (["dyna_9x6_3traps"] if args.quick else reevaluate.TEST_MAZES + TRAIN_A)
    jobs = [(m, "tuned B1", scheme(pk["progress"], pk["step"], f"tunedB1_{pk['set']}"), seed, eps)
            for pk in picks for m in mazes for seed in seeds]
    jobs += [("dyna_9x6_3traps", "baseline", scheme(0.1, 0.0, "B1_immediate_reward_punish"), seed, eps) for seed in seeds]
    rows = run(pool, _reeval_job, jobs, "fresh seeds")
    rows.sort(key=lambda r: (r["scheme"], r["maze"], r["seed"]))
    write(os.path.join(args.out, "reevaluation.csv"), rows)

    if not args.quick:
        jobs = [("tuned B1", f"tuned B1|{pk['set']}", k, seed, scheme(pk["progress"], pk["step"], f"tunedB1_{pk['set']}"))
                for pk in picks for k in (3, 4) for seed in TEST_SEEDS]
        rows = run(pool, _test_job, jobs, "3x and 4x")
        rows.sort(key=lambda r: (r["candidate"], r["scale"], r["seed"]))
        write(os.path.join(args.out, "test.csv"), rows)
    pool.close()

    if not args.quick:
        check_b1(args.out)
    print(f"saved {args.out}/grid.csv, picks.csv, reevaluation.csv" + ("" if args.quick else ", test.csv"))


def check_b1(out):
    """B1 re-tested here must equal B1 in the main experiment's re-evaluation (same code, same seeds)."""
    ref = os.path.join(ROOT, "results/2026-12-03_hpc30/reevaluation.csv")
    if not os.path.exists(ref):
        print("check skipped: results/2026-12-03_hpc30/reevaluation.csv not found")
        return
    mine = {int(r["seed"]): r["episodes_to_90"] for r in csv.DictReader(open(os.path.join(out, "reevaluation.csv")))
            if r["scheme"] == "B1_immediate_reward_punish"}
    theirs = {int(r["seed"]): r["episodes_to_90"] for r in csv.DictReader(open(ref))
              if r["scheme"] == "B1_immediate_reward_punish" and r["maze"] == "dyna_9x6_3traps"}
    same = [s for s in mine if s in theirs and float(mine[s]) == float(theirs[s])]
    print(f"check: B1 on the training maze, {len(same)} of {len(mine)} seeds identical to the main experiment"
          + ("" if len(same) == len(mine) else "  !! find the cause before using the results"))


# ---------------------------------------------------------------- report
def report(args):
    from scipy.stats import mannwhitneyu
    from compare_conditions import CONDITIONS, holm, path, use_dir
    if args.conditions_dir:
        use_dir(args.conditions_dir)
    import json

    picks = {r["set"]: r for r in csv.DictReader(open(os.path.join(args.out, "picks.csv")))}
    fresh = defaultdict(list)                              # (scheme, maze) -> n90 by seed
    for r in sorted(csv.DictReader(open(os.path.join(args.out, "reevaluation.csv"))), key=lambda r: int(r["seed"])):
        fresh[(r["scheme"], r["maze"])].append(float(r["episodes_to_90"]))
    test = defaultdict(list)                               # (set, scale) -> n90 by seed
    for r in sorted(csv.DictReader(open(os.path.join(args.out, "test.csv"))), key=lambda r: int(r["seed"])):
        test[(r["candidate"].split("|")[1], int(r["scale"]))].append(float(r["n90"]))
    sets = {"Single": "single", "Layouts": "A", "Sizes": "S", "Both": "B"}
    unseen = ["unseen_6x8", "unseen_7x7", "unseen_9x7", "unseen_11x8", "unseen_12x10"]

    print("tuned B1 per training set (grid: progress 0-1 x step 0 to -1, trap -5, wall -1):")
    for c, s in sets.items():
        if s in picks:
            pk = picks[s]
            print(f"  {c:8s} progress {float(pk['progress']):g}, step {float(pk['step']):g}   training fitness "
                  f"{float(pk['fitness']):.1f} (B1 {float(pk['b1_fitness']):.1f})")

    for c, s in sets.items():
        if s not in picks or not os.path.isdir(path(CONDITIONS[c]["evo"])):
            continue
        name = f"tunedB1_{s}"
        # per-seed values of the winners of this condition
        win = defaultdict(list)
        for r in sorted(csv.DictReader(open(path(CONDITIONS[c]["reeval"]))), key=lambda r: int(r["seed"])):
            if "_run" in r["scheme"]:
                win[(r["scheme"], r["maze"])].append(float(r["episodes_to_90"]))
        arch = defaultdict(list)
        for r in sorted(csv.DictReader(open(path(CONDITIONS[c]["arch"]))), key=lambda r: int(r["seed"])):
            if r["tag"].endswith(" winner"):
                arch[(r["candidate"], int(r["scale"]))].append(float(r["n90"]))
        schemes = sorted({k[0] for k in win})
        print(f"\n=== {c}: tuned B1 ({name}) vs the {len(schemes)} winners ===")
        outcomes = [("1x training maze", lambda w: win[(w, "dyna_9x6_3traps")], fresh[(name, "dyna_9x6_3traps")]),
                    ("3x copy (O1)", None, test[(s, 3)]), ("4x copy (O2)", None, test[(s, 4)])]
        cands = sorted({k[0] for k in arch})
        for label, get, tb in outcomes:
            if get is not None:
                ws = [get(w) for w in schemes]
            else:
                ws = [arch[(w, 3 if "3x" in label else 4)] for w in cands]
            ps = [mannwhitneyu(w, tb, alternative="two-sided").pvalue for w in ws]
            adj = holm(ps)
            means = [st.mean(w) for w in ws]
            faster = sum(1 for m, pa in zip(means, adj) if pa < 0.05 and m < st.mean(tb))
            slower = sum(1 for m, pa in zip(means, adj) if pa < 0.05 and m > st.mean(tb))
            below = sum(m < st.mean(tb) for m in means)
            print(f"  {label:18s} tuned B1 {st.mean(tb):6.1f}   winners median {st.median(means):6.1f}   "
                  f"winners faster: {faster:2d}, no difference: {len(ws) - faster - slower:2d}, slower: {slower:2d}"
                  f"   ({below} of {len(ws)} winners have a lower mean)")
        o3 = st.mean(st.mean(fresh[(name, m)]) for m in unseen)
        wo3 = [st.mean(st.mean(win[(w, m)]) for m in unseen) for w in schemes]
        print(f"  {'unseen mazes (O3)':18s} tuned B1 {o3:6.1f}   winners median {st.median(wo3):6.1f}   "
              f"({sum(v < o3 for v in wo3)} of {len(wo3)} winners have a lower mean)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["single", "A", "S", "B"])
    ap.add_argument("--out", default="results/tuned_b1")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true", help="150 episodes, 2 seeds, no 3x/4x test: code test only")
    ap.add_argument("--report", action="store_true", help="only compare the saved results with the winners")
    ap.add_argument("--conditions-dir", default=None, help="for --report: snapshot folder of the multi-maze results")
    args = ap.parse_args()
    if not os.path.isabs(args.out):
        args.out = os.path.join(ROOT, args.out)
    if args.report:
        report(args)
    else:
        search_and_test(args)


if __name__ == "__main__":
    main()
