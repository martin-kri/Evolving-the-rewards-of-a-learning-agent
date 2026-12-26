"""RQ2: do the evolved schemes still work on bigger mazes, and what repairs them?

Repair 1, the step cost: it is paid on every step, so on a longer path it adds up. The rule: on a k times
bigger maze (k times longer path), divide the step cost by k.
Repair 2, the trap penalty (plan: trap_test_plan.md): make it at least as large as the goal reward, 10.
We train the 60 winners of runs 10-29 on six mazes at 1x to 4x, unchanged, with these repairs, and without any step cost.

    python rq2.py run          # 136,560 trainings, meant for the cluster (hpc/tests.pbs) -> results/new/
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
NEW = ["unseen_9x7", "unseen_11x8", "unseen_12x10"]       # for the tests H2 and H3, and in T1 and T2
SEEN = ["unseen_7x7", "unseen_6x8"]                       # used in the pilot, so not in H2 and H3, but in T1 and T2
FOUR = SEEN + NEW[:2]                                     # the mazes of Fig. 4b, without the largest one
SIZES = (1, 2, 3, 4)
MAZES = {(name, k): get_maze(name, k) for name in [TRAIN_MAZE] + NEW + SEEN for k in SIZES}
FIELDS = ["layout", "size", "variant", "scheme", "seed", "step", "progress", "episodes", "learned", "n90"]


def versions(k):
    if k == 1:                                            # cost / 1 = cost, so nothing to divide
        return ("unchanged", "no_cost", "strong_trap")
    return ("unchanged", "cost_div_k", "no_cost", "strong_trap", "both")


def variant(scheme, v, k):
    """Version v of the scheme for a k times bigger maze."""
    if v in ("cost_div_k", "both"):                       # repair 1
        scheme = replace(scheme, step=scheme.step / k)
    if v in ("strong_trap", "both"):                      # repair 2: a stronger penalty stays as it is
        scheme = replace(scheme, trap=min(scheme.trap, -10.0))
    if v == "no_cost":
        scheme = replace(scheme, step=0.0)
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
            if v not in ("cost_div_k", "no_cost"):
                schemes.append(("B1", HAND_MADE, 40))     # it has no step cost, so these two change nothing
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
                  f"  {mean.get((layout, k, v, 'B1'), mean[layout, k, 'unchanged', 'B1'])[0]:5.0f}"
                  f"  {mean[layout, k, v, 'tunedB1'][0]:8.0f}")

    def relative(layout, k, v):            # mazes differ in difficulty, so divide by the episodes of B1
        return episodes(layout, k, v) / mean[layout, k, "unchanged", "B1"][0]

    def new_mazes(values, v):              # one value per winner: mean over the new mazes at 3x and 4x
        return np.mean([values(layout, k, v) for layout in NEW for k in (3, 4)], axis=0)

    def planned_tests(title, tests):       # name, +1 if more is better (-1 if less is better), before, after
        ps = [wilcoxon(x, y).pvalue for _, _, x, y in tests]          # paired: every winner against itself
        print(f"\n{title}: paired Wilcoxon test over the winners, Holm correction over the {len(tests)} tests")
        for (name, sign, x, y), p, p_holm in zip(tests, ps, holm(ps)):
            gain = sign * (y - x)
            print(f"  {name}\n      mean {np.mean(x):.3f} +- {sem(x):.3f} -> {np.mean(y):.3f} +- {sem(y):.3f}   better in {(gain > 0).sum()}, "
                  f"worse in {(gain < 0).sum()} of {len(x)}   p = {p:.2g}   Holm p = {p_holm:.2g}")

    planned_tests("Planned tests of the step-cost rule", [
        ("H1 training maze 3x, episodes: unchanged -> cost / k", -1,
         episodes(TRAIN_MAZE, 3, "unchanged"), episodes(TRAIN_MAZE, 3, "cost_div_k")),
        ("H1 training maze 4x, episodes: unchanged -> cost / k", -1,
         episodes(TRAIN_MAZE, 4, "unchanged"), episodes(TRAIN_MAZE, 4, "cost_div_k")),
        ("H2 new mazes, share learned: unchanged -> cost / k", +1,
         new_mazes(share, "unchanged"), new_mazes(share, "cost_div_k")),
        ("H3 new mazes, episodes relative to B1: no cost -> cost / k", -1,
         new_mazes(relative, "no_cost"), new_mazes(relative, "cost_div_k"))])

    def other_mazes(v):                    # one value per winner: mean over the five other mazes at 2x, 3x and 4x
        return np.mean([share(layout, k, v) for layout in SEEN + NEW for k in (2, 3, 4)], axis=0)

    planned_tests("Planned tests of the trap penalty (trap_test_plan.md)", [
        ("T1 five other mazes, share learned: unchanged -> strong trap penalty", +1,
         other_mazes("unchanged"), other_mazes("strong_trap")),
        ("T2 five other mazes, share learned: cost / k -> strong trap penalty", +1,
         other_mazes("cost_div_k"), other_mazes("strong_trap"))])

    # How much of the lost lead does the step-cost rule give back? Lead = compared with B1.
    lead = {k: np.mean(relative(TRAIN_MAZE, k, "unchanged")) for k in SIZES}
    back = {k: (lead[k] - np.mean(relative(TRAIN_MAZE, k, "cost_div_k"))) / (lead[k] - lead[1]) for k in (2, 3, 4)}
    print("\nTraining maze, episodes relative to B1:", {k: round(float(x), 2) for k, x in lead.items()})
    print("  part of the lost lead that the rule gives back:", {k: f"{x:.0%}" for k, x in back.items()})
    print("\nFour other mazes (without unseen_12x10), share of seeds that learn")
    for k in (2, 3, 4):
        b1, b1_strong = (np.mean([mean[layout, k, v, "B1"][1] for layout in FOUR]) for v in ("unchanged", "strong_trap"))
        x = {v: np.mean([share(layout, k, v) for layout in FOUR]) for v in versions(k)}
        print(f"  {k}x   " + "   ".join(f"{v} {y:.0%}" for v, y in x.items()) + f"   B1 {b1:.0%}, with trap -10 {b1_strong:.0%}")
    print("Four other mazes, episodes relative to the unchanged B1, with a trap penalty of at least 10")
    for name, schemes in (("winners", list(winners)), ("B1", ["B1"]), ("tuned B1", ["tunedB1"])):
        x = {k: np.mean([mean[layout, k, "strong_trap", w][0] / mean[layout, k, "unchanged", "B1"][0]
                         for layout in FOUR for w in schemes]) for k in (2, 3, 4)}
        print(f"  {name:9s}", "   ".join(f"{k}x {y:.2f}" for k, y in x.items()))

    x = np.mean([share(layout, 4, "unchanged") for layout in FOUR], axis=0)
    y = episodes(TRAIN_MAZE, 1, "unchanged")
    weak = np.array([s.trap > -5 for s in winners.values()])            # -5 is the hand-made value
    print(f"\n{weak.sum()} winners have a trap penalty below 5. Four other mazes at 4x, share learned: "
          f"{np.mean(x[weak]):.0%}, the others {np.mean(x[~weak]):.0%}")
    print(f"  training maze 1x: {np.mean(y[weak]):.0f} episodes, the others {np.mean(y[~weak]):.0f}")
    slower = np.sum(episodes(TRAIN_MAZE, 1, "no_cost") > episodes(TRAIN_MAZE, 1, "unchanged"))
    print(f"Training maze 1x: {slower} of {len(winners)} winners are slower without their step cost")

    print("\nBest possible chance to reach the goal, for a perfect agent (random moves can push it into a trap)")
    for layout in [TRAIN_MAZE] + FOUR + ["unseen_12x10"]:
        print(f"  {layout:16s}", ", ".join(f"{k}x {MAZES[layout, k].best_success():.1%}" for k in (1, 2)))

    print("\nTraining maze: Spearman correlation between the evolved step cost and the episodes")
    cost = [-s.step for s in winners.values()]
    for k in SIZES:
        rho, p = spearmanr(cost, episodes(TRAIN_MAZE, k, "unchanged"))
        print(f"  {k}x   rho = {rho:+.2f}   p = {p:.2g}")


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
