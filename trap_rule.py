"""Why do some winners never learn a bigger maze? Compare the best way to the goal with the best way into a trap.

With a step cost, a long way to the goal can be worth less than a short way into a trap. Then the
best the agent can do is to fall into the trap, and more training does not help. This can be computed
from the rewards alone, without any learning.

    python trap_rule.py             # about 3 minutes, saves results/new/rq2_trap_rule.csv
"""
import csv
import os

import numpy as np

from common import load_winners
from qlearning import DEFAULTS
from rq2 import FOLDER, MAZES, RUNS, load, variant, versions

OUT = "results/new/rq2_trap_rule.csv"


def best_return(maze, s, ending, gamma=DEFAULTS["gamma"]):
    """Best discounted return of an episode that ends at the goal or in a trap (`ending`).

    Value iteration for a perfect agent that never drifts. V[state] is the best return from this
    state with at most n steps left, and every round adds one step, up to the time limit. The other
    ending counts as impossible (-inf). Wandering until the time limit is not looked at.
    Only for schemes without delay (all winners have delay 0).
    """
    assert s.delay == 0
    nxt = np.array(maze.next_state)                       # (states, 4): next state of every action
    here = np.arange(len(nxt))[:, None]
    dist = np.array(maze.dist, float)
    goal = nxt == maze.goal
    trap = np.array(maze.is_trap)[nxt]
    r = s.step + s.wall * (nxt == here) + s.progress * (dist[here] - dist[nxt])     # as in qlearning.train
    V = np.full(len(nxt), -np.inf)
    for _ in range(DEFAULTS["time_limit_factor"] * maze.shortest_path):
        q = r + gamma * V[nxt]
        q = np.where(goal, r + s.goal if ending == "goal" else -np.inf, q)          # the episode ends here
        q = np.where(trap, r + s.trap if ending == "trap" else -np.inf, q)
        V = q.max(axis=1)
    return V[maze.start]


def wrong_incentive(maze, s):
    """True if the best way into a trap pays more than the best way to the goal."""
    return bool(best_return(maze, s, "goal") < best_return(maze, s, "trap") - 1e-9)   # 1e-9: rounding


def main():
    winners = load_winners(FOLDER, RUNS)
    flagged = {}
    for (layout, k), maze in MAZES.items():
        for v in versions(k):
            for name, s in winners.items():
                flagged[layout, k, v, name] = wrong_incentive(maze, variant(s, v, k))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layout", "size", "variant", "scheme", "flagged"])
        w.writerows([*key, flag] for key, flag in flagged.items())

    runs = load("results/rq2_step_cost.csv")              # what the trainings of RQ2 did
    print("Flagged = the best way into a trap pays more than the best way to the goal.")
    print("Before = step cost unchanged, after = step cost / size. Learned = trainings that learned, counted")
    print("before and after for the same winners: those that are flagged before.")
    print("maze             size  flagged before   learned before  flagged after    learned after")
    for layout, k in MAZES:
        rule = "unchanged" if k == 1 else "cost_div_k"                     # at 1x the rule changes nothing
        names = [n for n in winners if flagged[layout, k, "unchanged", n]]
        before = [learned for n in names for _, learned in runs[layout, k, "unchanged", n]]
        after = [learned for n in names for _, learned in runs[layout, k, rule, n]]
        still = sum(flagged[layout, k, rule, n] for n in winners)
        print(f"{layout:16s}  {k}x  {len(names):14d} {sum(before):9d} of {len(before):3d}"
              f"  {still:13d} {sum(after):9d} of {len(after):3d}")
    for v in versions(2):
        print(f"total flagged, {v}: {sum(flag for key, flag in flagged.items() if key[2] == v)}")


if __name__ == "__main__":
    main()
