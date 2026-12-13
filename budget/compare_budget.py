"""Budget test (budget/README.md): MAP-Elites vs random search (and DE) with 1000 instead of 5000
evaluations, on fresh seeds.

    python budget/compare_budget.py
    python budget/compare_budget.py --out results/budget1000/comparison

Main outcomes (unit = one run, its winner; fresh seeds 1000-1029, 500 episodes, 1000 = never):
    P1  single maze: mean episodes to 90% on the training maze
    P2  Layouts (set A): mean over its six training mazes of the mean over the 30 seeds
Main tests: MAP-Elites vs random search on P1 and P2 at 1000 evaluations, two-sided Mann-Whitney U,
A12 = P(MAP-Elites winner needs fewer episodes), Holm over the 2 tests.
"""
import argparse
import csv
import json
import os
import statistics as st
from collections import defaultdict

from scipy.stats import mannwhitneyu, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGOS = {"mapelites": "ME", "de": "DE", "random": "RS"}
TRAIN_A = ["dyna_9x6_3traps", "train_6x6", "train_8x6", "train_8x8", "train_10x8", "train_12x8"]
UNSEEN = ["unseen_6x8", "unseen_7x7", "unseen_9x7", "unseen_11x8", "unseen_12x10"]


def a12(x, y):
    return sum((a < b) + 0.5 * (a == b) for a in x for b in y) / (len(x) * len(y))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def path(p):
    return os.path.join(ROOT, p)


def load(folder, csvs):
    """Runs and fresh-seed means of one folder: runs[(algo, run)] = json, n90[(algo, run, maze)] = mean."""
    runs = {}
    for f in sorted(os.listdir(path(f"{folder}/evolution"))):
        if f.endswith(".json"):
            r = json.load(open(path(f"{folder}/evolution/{f}")))
            runs[(r["algo"], r["run"])] = r
    vals = defaultdict(list)
    for c in csvs:
        p = path(f"{folder}/{c}")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                vals[(r["scheme"], r["maze"])].append(float(r["episodes_to_90"]))
    n90 = {}
    for (scheme, maze), v in vals.items():
        if "_run" in scheme:
            a, r = scheme.rsplit("_run", 1)
            n90[(a, int(r), maze)] = st.mean(v)
    return runs, n90


def outcome(n90, a, r, mazes):
    return st.mean(n90[(a, r, m)] for m in mazes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single-1000", default="results/budget1000/single")
    ap.add_argument("--single-5000", default="results/2026-12-03_hpc30")
    ap.add_argument("--a-1000", default="results/budget1000/A")
    ap.add_argument("--a-5000", default="results/multimaze/A")
    ap.add_argument("--out", default=None, help="folder for results.csv (optional)")
    args = ap.parse_args()

    csvs = ["reevaluation.csv", "reevaluation_train.csv"]
    data = {("single", 1000): load(args.single_1000, csvs), ("single", 5000): load(args.single_5000, csvs),
            ("A", 1000): load(args.a_1000, csvs), ("A", 5000): load(args.a_5000, csvs)}
    mazes = {"single": ["dyna_9x6_3traps"], "A": TRAIN_A}
    label = {"single": "P1 single maze, training maze", "A": "P2 Layouts, its 6 training mazes"}
    out = []

    # check: a 1000 run repeats the first 1000 evaluations of the 5000 run with the same number
    print("check: training history of every 1000-evaluation run = first 1000 entries of the 5000 run")
    for s in ("single", "A"):
        short, full = data[(s, 1000)][0], data[(s, 5000)][0]
        same = [k for k in short if k in full and short[k]["history"] == full[k]["history"][:len(short[k]["history"])]]
        budgets = {r["budget"] for r in short.values()}
        print(f"  {s:6s}: {len(same)} of {len(short)} runs identical (budgets {sorted(budgets)})")
        if len(same) != len(short):
            print("  !! not all identical: find the cause before reading the tests")

    def vals(s, b, a, ms=None):
        runs, n90 = data[(s, b)]
        return [outcome(n90, aa, r, ms or mazes[s]) for (aa, r) in sorted(runs) if aa == a]

    def test(s, b, a1, a2, ms=None):
        x, y = vals(s, b, a1, ms), vals(s, b, a2, ms)
        p = mannwhitneyu(x, y, alternative="two-sided").pvalue
        return x, y, p

    print("\n=== MAIN: MAP-Elites vs random search at 1000 evaluations (A12 > 0.5 = MAP-Elites faster) ===")
    main_rows = []
    for s in ("single", "A"):
        x, y, p = test(s, 1000, "mapelites", "random")
        main_rows.append((s, x, y, p))
    for (s, x, y, p), pa in zip(main_rows, holm([r[3] for r in main_rows])):
        print(f"  {label[s]:34s} ME {st.median(x):6.1f}  RS {st.median(y):6.1f}  (n={len(x)}, {len(y)})"
              f"  A12={a12(x, y):.2f}  p={p:.3g}  Holm p={pa:.3g}")
        out.append(dict(analysis="main", set=s, budget=1000, comparison="ME vs RS", median_1=st.median(x),
                        median_2=st.median(y), A12=a12(x, y), p=p, p_holm=pa))

    print("\n=== SECONDARY 1 and 2: all pairs at 1000 and at 5000 evaluations (Holm within each budget) ===")
    for b in (1000, 5000):
        rows = []
        for s in ("single", "A"):
            for a1, a2 in (("mapelites", "random"), ("de", "mapelites"), ("de", "random")):
                x, y, p = test(s, b, a1, a2)
                rows.append((s, a1, a2, x, y, p))
        for (s, a1, a2, x, y, p), pa in zip(rows, holm([r[-1] for r in rows])):
            print(f"  {b} evals  {label[s][:22]:22s} {ALGOS[a1]} {st.median(x):6.1f} vs {ALGOS[a2]} {st.median(y):6.1f}"
                  f"  A12={a12(x, y):.2f}  p={p:.3g}  Holm p={pa:.3g}")
            out.append(dict(analysis="all pairs", set=s, budget=b, comparison=f"{ALGOS[a1]} vs {ALGOS[a2]}",
                            median_1=st.median(x), median_2=st.median(y), A12=a12(x, y), p=p, p_holm=pa))

    print("\n=== SECONDARY 3: winner's curse = fresh-seed score - training score (median, episodes) ===")
    for s in ("single", "A"):
        for b in (1000, 5000):
            runs, n90 = data[(s, b)]
            parts = []
            for a in ALGOS:
                train = [runs[k]["best"]["fitness"] for k in sorted(runs) if k[0] == a]
                fresh = vals(s, b, a)
                parts.append(f"{ALGOS[a]} {st.median(train):5.1f} -> {st.median(fresh):5.1f} (+{st.median([f - t for f, t in zip(fresh, train)]):4.1f})")
            print(f"  {s:6s} {b}:  " + "   ".join(parts))

    print("\n=== SECONDARY 4: what the extra 4000 evaluations buy (same run numbers, Wilcoxon signed-rank) ===")
    for s in ("single", "A"):
        for a in ALGOS:
            x, y = vals(s, 1000, a), vals(s, 5000, a)
            p = wilcoxon(x, y).pvalue if any(u != v for u, v in zip(x, y)) else 1.0
            print(f"  {s:6s} {ALGOS[a]}: 1000 evals {st.median(x):6.1f}  5000 evals {st.median(y):6.1f}"
                  f"  better at 5000 in {sum(v < u for u, v in zip(x, y))}/{len(x)} runs  p={p:.3g}")

    print("\n=== SECONDARY 5: Layouts on the unseen mazes (O3) and the 1x maze, MAP-Elites vs random search ===")
    for b in (1000, 5000):
        for name, ms in (("unseen (mean of 5)", UNSEEN), ("1x training maze", ["dyna_9x6_3traps"])):
            x, y, p = test("A", b, "mapelites", "random", ms)
            print(f"  {b} evals  {name:20s} ME {st.median(x):6.1f}  RS {st.median(y):6.1f}  A12={a12(x, y):.2f}  p={p:.3g}")

    if args.out:
        os.makedirs(path(args.out), exist_ok=True)
        with open(path(f"{args.out}/results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        print(f"\nsaved {args.out}/results.csv")


if __name__ == "__main__":
    main()
