"""E2: retrain the evolved schemes that failed at 3x or 4x in the transfer test, with twice the episodes.

The question: are the "too slow" failures (the goal is the best ending, but the agent did not
reach 90% in time) really only slow? With 1000 x size episodes instead of 500 x size they should
often learn. The "trap is better" failures (the rule says a trap is the best ending) are a
built-in control: they should stay failures however long we train.

Run from the repository folder (Python 3.12 or newer, like the other runs):
    python scaling/retest.py                       # every failed pair (runs 0-9)
    python scaling/retest.py --runs 5 6 7 8 9      # only some runs, e.g. one half per PC
    python scaling/retest.py --resume              # continue after a stop
    python scaling/retest.py --analyze             # the tables, from what is done so far
    python scaling/retest.py --dry-run             # only count the runs
    python scaling/retest.py --analyze --csv results/2026-11-29_e2_retest/retest.csv   # the saved run

Another run set (e.g. the HPC runs), with its own transfer test and rule:
    python scaling/retest.py --dirs results/2026-12-01_hpc --transfer results/scaling/transfer_hpc/transfer.csv \
        --rule results/scaling/rule_hpc/rule.csv --out results/e2_retest_hpc

Reads results/2026-11-26_scaling (the transfer test and the rule), writes
results/e2_retest/retest.csv (same columns as transfer.csv; results/ is ignored by git).
The run of 29 Nov 2026 (all 893 pairs, Python 3.13) is saved in results/2026-11-29_e2_retest/.

Same seeds as the transfer test (6000-6009). Note: with twice the episodes the exploration
(epsilon) also decays over twice as many episodes, so N90 is not comparable with the first test;
only "learned or not" is.
"""
import argparse
import csv
import os
import statistics
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import transfer  # noqa: E402

SNAP = os.path.join(ROOT, "results", "2026-11-26_scaling")
TRANSFER_CSV = os.path.join(SNAP, "scaling", "transfer_all", "transfer.csv")
RULE_CSV = os.path.join(SNAP, "scaling", "rule_all", "rule.csv")
OUT_DIR = os.path.join(ROOT, "results", "e2_retest")
OUT_CSV = os.path.join(OUT_DIR, "retest.csv")
COLUMNS = ["candidate", "source", "condition", "kind", "algo", "run", "cell", "scheme", "train_fitness",
           *transfer.GENES, "scale", "maze", "episodes", "seed", "drift", "slip", "train_slip", "learned",
           "n90", "final_success", "trap_falls"]
INFO = ["source", "condition", "kind", "algo", "run", "cell", "scheme", "train_fitness", *transfer.GENES]


def failed_pairs(scales, runs, threshold):
    """(candidate key, scale) of every evolved scheme that failed a size in the transfer test."""
    by, info = defaultdict(list), {}
    with open(TRANSFER_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "baseline" or int(r["scale"]) not in scales:
                continue
            if runs and int(r["run"]) not in runs:
                continue
            by[(r["candidate"], int(r["scale"]))].append(r["learned"] == "True")
            info[r["candidate"]] = {k: r[k] for k in INFO}
    pairs = sorted(p for p, v in by.items() if sum(v) / len(v) < threshold)
    return pairs, info, by


def short(key):
    """'results|elite|ME3_c45' -> 'elite|ME3_c45' (the folder name differs between copies)"""
    return "|".join(key.split("|")[1:])


def run(a):
    pairs, info, _ = failed_pairs(set(a.scales), set(a.runs or []), a.threshold)
    schemes = {short(transfer.candidate_key(c)): c["scheme"]
               for c in transfer.load_candidates(a.dirs, "learning", None)}
    missing = [k for k, _ in pairs if short(k) not in schemes]
    if missing:
        raise SystemExit(f"{len(missing)} failed schemes not found in {a.dirs}, e.g. {missing[0]}")
    seeds = list(range(transfer.SEEDS_START, transfer.SEEDS_START + a.seeds))
    done = set()
    if a.resume and os.path.exists(OUT_CSV):
        with open(OUT_CSV, newline="") as f:
            done = {(r["candidate"], int(r["scale"]), int(r["seed"])) for r in csv.DictReader(f)
                    if r.get("trap_falls") not in (None, "")}
    jobs = []
    for key, k in pairs:
        maze_name = transfer.SCALED[k]
        for seed in seeds:
            if (key, k, seed) not in done:
                jobs.append((key, k, maze_name, a.factor * 500 * k, seed, schemes[short(key)],
                             "uniform", 0.1, None))
    n3 = sum(1 for _, k in pairs if k == 3)
    print(f"failed pairs: {len(pairs)} ({n3} at 3x, {len(pairs) - n3} at 4x)"
          + (f", runs {' '.join(map(str, a.runs))}" if a.runs else ", all runs")
          + f"; {len(jobs)} training runs to do ({a.factor * 500} x size episodes, {a.seeds} seeds)")
    est = sum(2.0 if j[1] == 3 else 3.8 for j in jobs) / (a.workers or os.cpu_count() or 1) / 3600
    print(f"rough time: {est:.1f} h with {a.workers or os.cpu_count()} workers (measured: 2 s per 3x run, 4 s per 4x run)")
    if a.dry_run or not jobs:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    if a.resume and os.path.exists(OUT_CSV):        # keep only complete rows, then append
        with open(OUT_CSV, newline="") as f:
            keep = [r for r in csv.DictReader(f) if r.get("trap_falls") not in (None, "")]
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows({c: r.get(c, "") for c in COLUMNS} for r in keep)
    new_file = not (a.resume and os.path.exists(OUT_CSV))
    t0 = time.time()
    with open(OUT_CSV, "w" if new_file else "a", newline="") as f, Pool(a.workers) as pool:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(transfer._job, jobs, chunksize=2), 1):
            w.writerow({**info[row["candidate"]], **row})
            if i % 100 == 0 or i == len(jobs):
                f.flush()
                el = time.time() - t0
                print(f"  {i}/{len(jobs)}  {el / 60:.0f} min, about {el / i * (len(jobs) - i) / 60:.0f} min left", flush=True)
    print(f"saved {OUT_CSV}")


def analyze(a):
    csv_path = a.csv or OUT_CSV
    if not os.path.exists(csv_path):
        raise SystemExit(f"{csv_path} does not exist yet")
    rule, genes = {}, {}
    with open(RULE_CSV, newline="") as f:
        for r in csv.DictReader(f):
            rule[(r["candidate"], int(r["scale"]))] = r["best_ending"]
            genes[(r["candidate"], int(r["scale"]))] = r
    before = failed_pairs(set(a.scales), set(), a.threshold)[2]
    after = defaultdict(list)
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            after[(r["candidate"], int(r["scale"]))].append(r["learned"] == "True")
    complete = {p: v for p, v in after.items() if len(v) >= a.seeds}
    if not complete:
        raise SystemExit("no pair has all its seeds yet")
    print(f"pairs with all {a.seeds} seeds: {len(complete)} of {len(after)} started\n")
    print("A scheme learns a size if at least 80% of its seeds reach 90% success.")
    print("'trap is better' = the rule says a trap (or the time limit) is the best ending at that size;")
    print("'too slow' = the goal is the best ending, but the scheme failed with 500 x size episodes.\n")
    print(f"{'size':>5s} {'failure kind':16s}{'pairs':>7s}{'learn now':>11s}{'share':>8s}"
          f"{'seeds learning: before':>24s}{'after':>8s}")
    table = {}
    for k in sorted({k for _, k in complete}) + ["all"]:
        for kind in ("trap is better", "too slow"):
            ps = [p for p in complete if (k == "all" or p[1] == k)
                  and (rule.get(p) != "goal") == (kind == "trap is better")]
            if not ps:
                continue
            learn = sum(sum(complete[p]) / len(complete[p]) >= a.threshold for p in ps)
            sb = statistics.mean(sum(before[p]) / len(before[p]) for p in ps)
            sa = statistics.mean(sum(complete[p]) / len(complete[p]) for p in ps)
            table[(k, kind)] = (learn, len(ps) - learn)
            print(f"{str(k) + ('x' if k != 'all' else ''):>5s} {kind:16s}{len(ps):7d}{learn:11d}{learn / len(ps):8.0%}"
                  f"{sb:24.0%}{sa:8.0%}")
    if ("all", "trap is better") in table and ("all", "too slow") in table:
        x, y = table[("all", "trap is better")], table[("all", "too slow")]
        try:
            from scipy.stats import fisher_exact
            p = fisher_exact([list(x), list(y)])[1]
            print(f"\nFisher's exact test, learn now vs still fail, 'trap is better' vs 'too slow': p = {p:.2g}")
        except ImportError:
            print("\n(scipy not installed: no Fisher test)")
    def learns(p):
        return sum(complete[p]) / len(complete[p]) >= a.threshold

    def delay(p):
        d = genes[p]["delay"]
        return 999.0 if d == "end" else float(d)

    print(f"\nby feedback delay (the rule assumes the agent maximises the true return; with long delays a")
    print(f"tabular learner cannot credit a reward to the move that earned it):")
    for lo, hi in ((0, a.delay_split), (a.delay_split, 1000)):
        for kind in ("trap is better", "too slow"):
            ps = [p for p in complete if (rule.get(p) != "goal") == (kind == "trap is better")
                  and lo <= delay(p) < hi]
            if ps:
                n = sum(map(learns, ps))
                span = f"{lo:g} to {hi:g}" if hi < 1000 else f"{lo:g} or more"
                print(f"  delay {span:12s} {kind:16s}{len(ps):5d} pairs, learn now {n:4d} ({n / len(ps):.0%})")
    slow = [p for p in complete if rule.get(p) == "goal"]
    ok = [p for p in slow if learns(p)]
    stuck = [p for p in slow if sum(complete[p]) == 0]
    print(f"\n'too slow' pairs: learn now {len(ok)}, some seeds {len(slow) - len(ok) - len(stuck)}, "
          f"not one seed {len(stuck)} (a possible third kind of failure)")
    if ok and stuck:
        print(f"  medians, learn now vs not one seed:")
        for g in ("margin", *transfer.GENES):
            v = lambda ps: statistics.median(999.0 if genes[p][g] == "end" else float(genes[p][g]) for p in ps)  # noqa: E731
            print(f"    {g:9s} {v(ok):+8.2f} {v(stuck):+8.2f}")


def main():
    global TRANSFER_CSV, RULE_CSV, OUT_DIR, OUT_CSV
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirs", nargs="+", default=[SNAP],
                   help="folder(s) with the runs (evolution/*.json) the transfer test used (default: 2026-11-26_scaling)")
    p.add_argument("--transfer", default=TRANSFER_CSV, help="the transfer.csv whose failures are retested")
    p.add_argument("--rule", default=RULE_CSV, help="the rule.csv for the same runs (failure kind)")
    p.add_argument("--out", default=OUT_DIR, help="output folder (default: results/e2_retest)")
    p.add_argument("--runs", nargs="+", type=int, help="only these run numbers (default: all)")
    p.add_argument("--scales", nargs="+", type=int, default=[3, 4])
    p.add_argument("--factor", type=int, default=2, help="episodes = factor x 500 x size (default 2)")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--csv", help="--analyze: the retest.csv to read (default: results/e2_retest/retest.csv)")
    p.add_argument("--delay-split", type=float, default=20, help="--analyze: delay (steps) where the table splits")
    a = p.parse_args()
    TRANSFER_CSV, RULE_CSV = a.transfer, a.rule
    OUT_DIR, OUT_CSV = a.out, os.path.join(a.out, "retest.csv")
    if a.analyze:
        analyze(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
