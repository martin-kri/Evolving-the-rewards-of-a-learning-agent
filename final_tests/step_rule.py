"""Final test for RQ2: does dividing the evolved step cost by the maze size repair the evolved schemes?
Plan, hypotheses and predictions: final_tests/README.md.

    python final_tests/step_rule.py run --workers 32            all training runs (cluster)
    python final_tests/step_rule.py run --quick --workers 2     code test, a few minutes
    python final_tests/step_rule.py report                      tests and tables (needs scipy)
"""
import argparse
import csv
import dataclasses
import functools
import os

from common import B1, MAIN_RUNS, ROOT, TUNED, holm, run_jobs

import gridmaze
import transfer
from qlearning import train

TRAIN = "dyna_9x6_3traps"
NEW = ["unseen_9x7", "unseen_11x8", "unseen_12x10"]       # never scaled before this test: H2 and H3
SEEN = ["unseen_7x7", "unseen_6x8"]                       # used in the pilot: secondary
MECH = ["same_net", "full_cost_more_net", "optimism"]
KEY = ["layout", "size", "variant", "scheme", "seed"]


@functools.lru_cache(maxsize=None)
def maze(layout, k):
    rows = gridmaze.LAYOUTS[layout]
    return gridmaze.Maze(f"{layout}x{k}", rows if k == 1 else gridmaze.scale_layout(rows, k))


def variant(s, v, k):
    """The scheme with a changed step cost c or progress weight w on the k-times larger maze.
    A step towards the goal pays w - c, its "net progress"."""
    c, w = -s.step, s.progress
    q = 0.0
    if v == "unchanged":
        pass
    elif v == "cost_div_k":                 # the rule
        c = c / k
    elif v == "no_cost":
        c = 0.0
    elif v == "same_net":                   # cost / k, but the net progress stays as evolved
        c, w = c / k, w - c * (1 - 1 / k)
    elif v == "full_cost_more_net":         # full cost, but the net progress of cost_div_k
        w = w + c * (1 - 1 / k)
    elif v == "optimism":                   # no cost, its optimism put back: Q starts at c / (1 - gamma)
        c, q = 0.0, 20 * c
    else:
        raise ValueError(v)
    return dataclasses.replace(s, step=-c, progress=w), q


def _job(job):
    layout, k, v, name, seed, scheme, episodes = job
    s, q = variant(scheme, v, k)
    n = train(maze(layout, k), s, seed, episodes=episodes, q_start=q, stop_at_90=True)["episodes_to_90"]
    return dict(layout=layout, size=k, variant=v, scheme=name, seed=seed, step=round(s.step, 6),
                progress=round(s.progress, 6), episodes=episodes, learned=n is not None, n90=n or 2 * episodes)


def jobs(quick=False):
    runs = [10, 11] if quick else list(range(10, 30))
    winners = [(f"{transfer.ALGO_SHORT[c['algo']]}{c['run']}", c["scheme"])
               for c in transfer.load_candidates([MAIN_RUNS], "none", runs)]
    ns, nb = (2, 2) if quick else (20, 40)
    out = []
    for layout in ([TRAIN, NEW[0]] if quick else [TRAIN] + NEW + SEEN):
        for k in ((1, 3) if quick else (1, 2, 3, 4)):
            vs = ["unchanged", "cost_div_k", "no_cost"] + (MECH if layout == TRAIN else [])
            if k == 1:                       # dividing by 1 changes nothing
                vs = ["unchanged", "no_cost"] + (["optimism"] if layout == TRAIN else [])
            for v in vs:
                sch = [(n, s, ns) for n, s in winners] + [("tunedB1", TUNED, nb)]
                if v == "unchanged":
                    sch.append(("B1", B1, nb))
                out += [(layout, k, v, n, 30000 + i, s, 500 * k) for n, s, m in sch for i in range(m)]
    return sorted(out, key=lambda j: -j[1] * maze(j[0], j[1]).n_states)      # the long ones first


def report(path):
    import numpy as np
    from scipy.stats import wilcoxon
    rows = list(csv.DictReader(open(path)))
    val, lea = {}, {}
    for r in rows:
        k = (r["layout"], int(r["size"]), r["variant"], r["scheme"])
        val.setdefault(k, {})[int(r["seed"])] = float(r["n90"])
        lea.setdefault(k, []).append(r["learned"] == "True")
    W = sorted({r["scheme"] for r in rows} - {"B1", "tunedB1"})
    rng = np.random.default_rng(1)
    expected = len(jobs()) if len(W) > 10 else len(jobs(True))
    print(f"{len(rows)} of {expected} training runs, {len(W)} winners" + ("" if len(rows) == expected else "   !! INCOMPLETE"))
    layouts = [l for l in [TRAIN] + NEW + SEEN if any(r["layout"] == l for r in rows)]
    sizes = sorted({int(r["size"]) for r in rows})
    big = [k for k in sizes if k >= 3]
    m = lambda l, k, v: np.array([np.mean(list(val[l, k, v, w].values())) for w in W])
    p = lambda l, k, v: np.array([np.mean(lea[l, k, v, w]) for w in W])
    b1 = lambda l, k: np.mean(list(val[l, k, "unchanged", "B1"].values()))

    def boot(x, f=np.median, n=10000):
        return np.percentile([f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)], [2.5, 97.5])

    def wil(x, y):
        return 1.0 if np.allclose(x, y) else wilcoxon(x, y).pvalue

    print("\n=== MAIN TESTS (unit: the winner of one run; paired two-sided Wilcoxon; Holm over all lines) ===")
    tests = []
    for k in big:
        x, y = m(TRAIN, k, "unchanged"), m(TRAIN, k, "cost_div_k")
        tests.append((f"H1 training maze {k}x: cost/k vs unchanged, episodes saved (%)", 100 * (1 - y / x), wil(x, y)))
    new = [l for l in NEW if l in layouts]
    if new:
        cells = [(l, k) for l in new for k in big]
        a, b = (np.mean([p(l, k, v) for l, k in cells], axis=0) for v in ("unchanged", "cost_div_k"))
        tests.append(("H2 new mazes: share of seeds learned, cost/k minus unchanged (points)", 100 * (b - a), wil(a, b)))
        c, d = (np.mean([m(l, k, v) / b1(l, k) for l, k in cells], axis=0) for v in ("no_cost", "cost_div_k"))
        tests.append(("H3 new mazes: cost/k vs no cost, episodes relative to B1 saved (%)", 100 * (1 - d / c), wil(c, d)))
    for (name, e, pv), ph in zip(tests, holm([t[2] for t in tests])):
        lo, hi = boot(e)
        print(f"  {name}\n      median {np.median(e):+.1f} [95% CI {lo:+.1f}, {hi:+.1f}]  mean {e.mean():+.1f}  better in {(e > 1e-9).sum()}, "
              f"worse in {(e < -1e-9).sum()} of {len(e)}  p={pv:.2g}  Holm p={ph:.2g}")

    print("\n=== SECONDARY 1: mechanism on the training maze (episodes saved against unchanged, %) ===")
    for k in big:
        x = m(TRAIN, k, "unchanged")
        for v in ["cost_div_k", "no_cost"] + MECH:
            e = 100 * (1 - m(TRAIN, k, v) / x); lo, hi = boot(e)
            print(f"  {k}x {v:19s} median {np.median(e):+6.1f} [{lo:+.1f}, {hi:+.1f}]   p={wil(x, m(TRAIN, k, v)):.2g}")

    print("\n=== SECONDARY 2: against B1 (median over winners of mean episodes / B1's mean; CI over runs and B1's seeds) ===")
    print("  share = seeds that learn: mean over winners; tuned = tuned B1 with the same change")
    for l in layouts:
        for k in sizes:
            B = np.array(list(val[l, k, "unchanged", "B1"].values())); line = []
            for v in ("unchanged", "cost_div_k", "no_cost"):
                if (l, k, v, W[0]) not in val:
                    continue
                x = m(l, k, v)
                q = [np.median(x[rng.integers(0, len(x), len(x))]) / B[rng.integers(0, len(B), len(B))].mean() for _ in range(4000)]
                lo, hi = np.percentile(q, [2.5, 97.5])
                t = np.mean(list(val[l, k, v, "tunedB1"].values())) / B.mean()
                line.append(f"{v} {np.median(x) / B.mean():.2f} [{lo:.2f}, {hi:.2f}] share {p(l, k, v).mean():.2f} tuned {t:.2f}")
            print(f"  {l:16s} {k}x  B1 {B.mean():6.0f} (share {np.mean(lea[l, k, 'unchanged', 'B1']):.2f})  | " + " | ".join(line))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "report", "count"])
    ap.add_argument("--out", default=None, help="CSV file (default results/final_rq2/step_rule.csv; --quick: results/final_quick/...)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "results", "final_quick" if a.quick else "final_rq2", "step_rule.csv")
    if a.what == "run":
        run_jobs(_job, jobs(a.quick), KEY, out, a.workers)
    elif a.what == "count":
        J = jobs(a.quick); print(len(J), "training runs,", sum(j[6] for j in J), "episodes at most")
    else:
        report(out)
