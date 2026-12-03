"""scaling/rule.py against a brute-force search over every path (small mazes, short time limit).

The brute force is written from the description of the reward timing in qlearning.train(), not
from rule.py: every action sequence is walked, the step rewards (wall, step, progress) of each move
are paid at step min(t + k, tau - 1), and the goal or trap reward at the last step.
"""
import itertools
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scaling")):
    if p not in sys.path:
        sys.path.insert(0, p)

import rule  # noqa: E402
from gridmaze import Maze  # noqa: E402
from qlearning import DEFAULTS  # noqa: E402
from rewards import RewardScheme  # noqa: E402

MAZES = [
    Maze("tiny_trap", ["S.T",
                       ".#.",
                       "..G"], slip=0.0),
    Maze("tiny_two_traps", ["S..#",
                            "T#..",
                            "...G",
                            ".T.."], slip=0.0),
]
T_LIMIT = 7          # 4^7 action sequences at most: small enough for the brute force

SCHEMES = [
    RewardScheme("plain", goal=10, trap=-5, wall=-1, step=-0.5, progress=0.3, delay=0),
    RewardScheme("step_cost_trap_wins", goal=10, trap=-1, step=-2.0, delay=0),
    RewardScheme("delay_1", goal=10, trap=-8, wall=-2, step=-0.4, progress=0.5, delay=1),
    RewardScheme("delay_3", goal=10, trap=-3, wall=-0.5, step=-1.0, progress=0.8, delay=3),
    RewardScheme("delay_long", goal=10, trap=-20, wall=-5, step=-0.1, progress=1.0, delay=30),
    RewardScheme("delay_end", goal=10, trap=-2, wall=-1, step=-0.7, progress=0.2, delay="end"),
    RewardScheme("positive_steps", goal=10, trap=0, wall=0, step=0.3, delay=2),
    RewardScheme("minigrid", goal=10, trap=0, step=0, minigrid_goal=True),
    RewardScheme("minigrid_delay", goal=10, trap=-4, step=-0.2, progress=0.4, delay=2, minigrid_goal=True),
]


def brute_force(maze, scheme, gamma, T):
    """Best return and length of the shortest best path for each ending, by walking every path."""
    k = math.inf if scheme.delay == "end" else scheme.delay
    d = maze.dist
    sg = DEFAULTS["shaping_gamma"]
    best = {"goal": [-math.inf, 0], "trap": [-math.inf, 0], "timeout": [-math.inf, 0]}
    found = set()

    for actions in itertools.product(range(4), repeat=T):
        s, earned = maze.start, []
        for t, a in enumerate(actions):
            ns = maze.next_state[s][a]
            earned.append(scheme.step + (scheme.wall if ns == s else 0.0)
                          + scheme.progress * (d[s] - sg * d[ns]))
            tau = t + 1
            if ns == maze.goal:
                ending = "goal"
                end_reward = scheme.goal * (1 - 0.9 * tau / T) if scheme.minigrid_goal else scheme.goal
            elif maze.is_trap[ns]:
                ending, end_reward = "trap", scheme.trap
            elif tau == T:
                ending, end_reward = "timeout", 0.0
            else:
                s = ns
                continue
            key = (ending, tuple(actions[:tau]))
            if key in found:            # the same path is the prefix of many action sequences
                break
            found.add(key)
            ret = sum(gamma ** min(i + k, tau - 1) * r for i, r in enumerate(earned)) + gamma ** (tau - 1) * end_reward
            b = best[ending]
            tol = 1e-12 * abs(b[0]) if math.isfinite(b[0]) else 0.0
            if ret > b[0] + tol:
                b[0], b[1] = ret, tau
            elif abs(ret - b[0]) <= tol and tau < b[1]:
                b[1] = tau                  # an equally good, shorter path: rule.py reports the shortest
            break
    return best


class TestRuleAgainstBruteForce(unittest.TestCase):
    def check(self, gamma):
        for maze in MAZES:
            res = rule.best_returns(maze, SCHEMES, gamma=gamma, time_limit=T_LIMIT)
            for scheme, r in zip(SCHEMES, res):
                bf = brute_force(maze, scheme, gamma, T_LIMIT)
                for e in ("goal", "trap", "timeout"):
                    with self.subTest(maze=maze.name, scheme=scheme.name, gamma=gamma, ending=e):
                        want, got = bf[e][0], r[f"ret_{e}"]
                        if math.isinf(want):
                            self.assertEqual(got, want)
                        else:
                            self.assertAlmostEqual(got, want, delta=1e-9 * max(1.0, abs(want)))
                        if e != "timeout" and math.isfinite(want):
                            self.assertEqual(r[f"len_{e}"], bf[e][1])

    def test_gamma_095(self):
        self.check(0.95)

    def test_gamma_099(self):
        self.check(0.99)

    def test_judge(self):
        self.assertEqual(rule.judge(dict(ret_goal=1.0, ret_trap=0.5, ret_timeout=-1.0)), ("goal", 0.5))
        ending, margin = rule.judge(dict(ret_goal=-2.0, ret_trap=-1.0, ret_timeout=-math.inf))
        self.assertEqual((ending, margin), ("trap", -1.0))
        self.assertEqual(rule.judge(dict(ret_goal=1.0, ret_trap=1.0, ret_timeout=0.0))[0], "goal")   # tie: goal

    def test_large_maze_stays_finite(self):
        """The recursion has no factor above 1, so the biggest maze gives finite returns."""
        import transfer
        maze = transfer._maze(transfer.SCALED[5])
        res = rule.best_returns(maze, SCHEMES[:3], gamma=0.99)
        for r in res:
            self.assertTrue(math.isfinite(r["ret_goal"]))
            self.assertTrue(math.isfinite(r["ret_timeout"]))


if __name__ == "__main__":
    unittest.main()
