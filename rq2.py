"""RQ2: do the evolved schemes still work on bigger mazes, and does dividing the step cost help?

A step cost is paid on every step, so on a longer path it adds up. The rule we test: on a k times
bigger maze (k times longer path), divide the step cost by k.
We train the 60 winners of runs 10-29 on six mazes at 1x to 4x, with three versions of the step cost.

    python rq2.py run          # 82,800 trainings, meant for the cluster (hpc/tests.pbs) -> results/new/
    python rq2.py report       # tables and tests from the stored results/rq2_step_cost.csv
"""
import argparse
import csv
import os
from dataclasses import replace

import numpy as np
from scipy.stats import sem, spearmanr, wilcoxon

from common import holm, load_winners, run_jobs
from gridmaze import TRAIN_MAZE, get_maze
from qlearning import train
from rewards import HAND_MADE, TUNED

FOLDER, RUNS = "results/evolution_runs_00-29", range(10, 30)
NEW = ["unseen_9x7", "unseen_11x8", "unseen_12x10"]       # for the tests H2 and H3
SEEN = ["unseen_7x7", "unseen_6x8"]                       # used in the pilot, so only described
FOUR = SEEN + NEW[:2]                                     # the mazes of Fig. 4b, without the largest one
SIZES = (1, 2, 3, 4)
MAZES = {(name, k): get_maze(name, k) for name in [TRAIN_MAZE] + NEW + SEEN for k in SIZES}
FIELDS = ["layout", "size", "variant", "scheme", "seed", "step", "progress", "episodes", "learned", "n90"]


def versions(k):
    return ("unchanged", "no_cost") if k == 1 else ("unchanged", "cost_div_k", "no_cost")   # x / 1 = x


def variant(scheme, v, k):
    """The scheme with the step cost of version v for a k times bigger maze."""
    if v == "cost_div_k":                                 # the rule
        return replace(scheme, step=scheme.step / k)
    if v == "no_cost":
        return replace(scheme, step=0.0)
    return scheme


def _job(job):
    layout, k, v, name, seed, scheme = job
    episodes = 500 * k                                    # a bigger maze needs more exploration
    n = train(MAZES[layout, k], scheme, seed, episodes=episodes, stop_at_90=True)["episodes_to_90"]
    return (layout, k, v, name, seed, round(scheme.step, 6), round(scheme.progress, 6), episodes,
            n is not None, 2 * episodes if n is None else n)


def jobs(quick):
    winners = load_winners(FOLDER, RUNS[:2] if quick else RUNS)
    out = []
    for layout, k in MAZES:
        for v in versions(k):
            schemes = [(name, s, 20) for name, s in winners.items()] + [("tunedB1", TUNED, 40)]
            if v == "unchanged":
                schemes.append(("B1", HAND_MADE, 40))     # it has no step cost, so nothing to change
            for name, s, n_seeds in schemes:
                seeds = range(30000, 30000 + (1 if quick else n_seeds))
                out += [(layout, k, v, name, seed, variant(s, v, k)) for seed in seeds]
    return out


def load(path):
    """The result file as a dict (layout, size, version, scheme) -> [(episodes, learned) per seed]."""
    runs = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = r["layout"], int(r["size"]), r["variant"], r["scheme"]
            runs.setdefault(key, []).append((float(r["n90"]), r["learned"] == "True"))
    return runs


def report(path):
    mean = {key: np.mean(x, axis=0) for key, x in load(path).items()}      # -> (mean episodes, share learned)
    winners = {w: s for w, s in load_winners(FOLDER, RUNS).items() if (TRAIN_MAZE, 1, "unchanged", w) in mean}

    def episodes(layout, k, v):            # one value per winner: mean over its seeds
        return np.array([mean[layout, k, v, w][0] for w in winners])

    def share(layout, k, v):               # one value per winner: share of its seeds that learned
        return np.array([mean[layout, k, v, w][1] for w in winners])

    print(f"{len(winners)} winners: mean +- standard error over the winners. B1 and tuned B1: mean over their seeds")
    print(f"{'maze':16s} size  {'version':11s} {'episodes':>15s}  {'share learned':>14s}     B1  tuned B1")
    for layout, k in MAZES:
        for v in versions(k):
            x, y = episodes(layout, k, v), share(layout, k, v)
            print(f"{layout:16s}  {k}x   {v:11s} {np.mean(x):6.0f} +- {sem(x):5.1f}   {np.mean(y):.2f} +- {sem(y):.3f}"
                  f"  {mean[layout, k, 'unchanged', 'B1'][0]:5.0f}  {mean[layout, k, v, 'tunedB1'][0]:8.0f}")

    def relative(layout, k, v):            # mazes differ in difficulty, so divide by the episodes of B1
        return episodes(layout, k, v) / mean[layout, k, "unchanged", "B1"][0]

    def new_mazes(values, v):              # one value per winner: mean over the new mazes at 3x and 4x
        return np.mean([values(layout, k, v) for layout in NEW for k in (3, 4)], axis=0)

    # The four planned tests: name, +1 if more is better (-1 if less is better), values before and after.
    tests = [
        ("H1 training maze 3x, episodes: unchanged -> cost / k", -1,
         episodes(TRAIN_MAZE, 3, "unchanged"), episodes(TRAIN_MAZE, 3, "cost_div_k")),
        ("H1 training maze 4x, episodes: unchanged -> cost / k", -1,
         episodes(TRAIN_MAZE, 4, "unchanged"), episodes(TRAIN_MAZE, 4, "cost_div_k")),
        ("H2 new mazes, share learned: unchanged -> cost / k", +1,
         new_mazes(share, "unchanged"), new_mazes(share, "cost_div_k")),
        ("H3 new mazes, episodes relative to B1: no cost -> cost / k", -1,
         new_mazes(relative, "no_cost"), new_mazes(relative, "cost_div_k"))]
    ps = [wilcoxon(x, y).pvalue for _, _, x, y in tests]          # paired: every winner against itself
    print("\nPlanned tests: paired Wilcoxon test over the winners, Holm correction over the four")
    for (name, sign, x, y), p, p_holm in zip(tests, ps, holm(ps)):
        gain = sign * (y - x)
        print(f"  {name}\n      mean {np.mean(x):.2f} -> {np.mean(y):.2f}   better in {(gain > 0).sum()}, "
              f"worse in {(gain < 0).sum()} of {len(x)}   p = {p:.2g}   Holm p = {p_holm:.2g}")

    # How much of the loss does the rule give back? Loss = compared with B1, which has no step cost.
    lead = {k: np.mean(relative(TRAIN_MAZE, k, "unchanged")) for k in SIZES}
    back = {k: (lead[k] - np.mean(relative(TRAIN_MAZE, k, "cost_div_k"))) / (lead[k] - lead[1]) for k in (2, 3, 4)}
    print("\nTraining maze, episodes relative to B1:", {k: round(float(x), 2) for k, x in lead.items()})
    print("  part of the lost lead that the rule gives back:", {k: f"{x:.0%}" for k, x in back.items()})
    print("Four other mazes (without unseen_12x10), share of seeds that learn")
    for k in (2, 3, 4):
        b1 = np.mean([mean[layout, k, "unchanged", "B1"][1] for layout in FOUR])
        x, y, z = (np.mean([share(layout, k, v) for layout in FOUR]) for v in ("unchanged", "cost_div_k", "no_cost"))
        print(f"  {k}x   B1 {b1:.0%}   unchanged {x:.0%}   cost / k {y:.0%}   no cost {z:.0%}"
              f"   given back {(y - x) / (b1 - x):.0%}")
    strong = np.array([s.trap <= -5 for s in winners.values()])         # -5 is the hand-made value
    print(f"  4x, {strong.sum()} winners with a trap penalty of at least 5 against the {(~strong).sum()} weaker ones:")
    for v in ("unchanged", "cost_div_k"):
        x = np.mean([share(layout, 4, v) for layout in FOUR], axis=0)
        rho = spearmanr([-s.trap for s in winners.values()], x)[0]
        print(f"      {v:10s} {np.mean(x[strong]):.1%} and {np.mean(x[~strong]):.1%}   Spearman rho = {rho:+.2f}")
    x = episodes(TRAIN_MAZE, 1, "unchanged")
    print(f"      training maze 1x: {np.mean(x[strong]):.0f} and {np.mean(x[~strong]):.0f} episodes")
    for v in ("cost_div_k", "unchanged"):
        x = np.mean([relative(layout, k, v) for layout in NEW[:2] for k in (3, 4)])
        print(f"New mazes 9x7 and 11x8 at 3x and 4x, {v}: {x:.2f} times the episodes of B1")
    slower = np.sum(episodes(TRAIN_MAZE, 1, "no_cost") > episodes(TRAIN_MAZE, 1, "unchanged"))
    print(f"Training maze 1x: {slower} of {len(winners)} winners are slower without their step cost")

    print("\nBest possible chance to reach the goal, for a perfect agent (random moves can push it into a trap)")
    for layout in [TRAIN_MAZE] + FOUR + ["unseen_12x10"]:
        print(f"  {layout:16s}", ", ".join(f"{k}x {MAZES[layout, k].best_success():.1%}" for k in (1, 2)))

    print("\nTraining maze: Spearman correlation between the evolved step cost and the episodes")
    cost = [-s.step for s in winners.values()]
    for v in ("unchanged", "cost_div_k"):
        for k in SIZES:
            if v in versions(k):
                rho, p = spearmanr(cost, episodes(TRAIN_MAZE, k, v))
                print(f"  {v:11s} {k}x   rho = {rho:+.2f}   p = {p:.2g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "report"])
    ap.add_argument("--file", help="CSV file, if not the default one")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true", help="6 winners and 1 seed only, to try the code")
    a = ap.parse_args()
    if a.what == "run":
        run_jobs(_job, jobs(a.quick), FIELDS, a.file or "results/new/rq2_step_cost.csv", a.workers)
    else:
        report(a.file or "results/rq2_step_cost.csv")
