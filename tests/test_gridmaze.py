"""Drift (slip) of gridmaze.py: move probabilities, the sampled moves, and best_success()."""
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gridmaze import ACTIONS, SIDEWAYS, Maze, get_maze  # noqa: E402


class TestDrift(unittest.TestCase):
    def test_move_probabilities(self):
        uni = get_maze("dyna_9x6_3traps").move_probabilities()               # uniform, slip 0.1
        side = get_maze("dyna_9x6_3traps", slip=0.2, drift="sideways").move_probabilities()
        for a in range(4):
            self.assertAlmostEqual(sum(uni[a]), 1.0)
            self.assertAlmostEqual(sum(side[a]), 1.0)
            self.assertAlmostEqual(uni[a][a], 0.925)                         # 0.9 + 0.1 / 4
            for b in range(4):
                if b != a:
                    self.assertAlmostEqual(uni[a][b], 0.025)
            self.assertAlmostEqual(side[a][a], 0.8)                          # the lecture's 80 / 10 / 10
            for b in range(4):
                want = 0.1 if b in SIDEWAYS[a] else (0.8 if b == a else 0.0)
                self.assertAlmostEqual(side[a][b], want)
        for a, (b, c) in enumerate(SIDEWAYS):                                 # sideways = at a right angle
            for x in (b, c):
                self.assertEqual(ACTIONS[a][0] * ACTIONS[x][0] + ACTIONS[a][1] * ACTIONS[x][1], 0)

    def test_sampled_moves_follow_the_probabilities(self):
        """maze.step() draws the actual move with the probabilities of move_probabilities()."""
        rows = [".....", ".....", "..S..", ".....", "....G"]                   # open floor around S
        for drift, slip in (("uniform", 0.1), ("sideways", 0.2), ("uniform", 0.4)):
            maze = Maze("open", rows, slip=slip, drift=drift)
            probs = maze.move_probabilities()
            rng = random.Random(123)
            n = 40000
            for a in range(4):
                counts = [0] * 4
                for _ in range(n):
                    ns = maze.step(maze.start, a, rng)[0]
                    counts[[maze.next_state[maze.start][b] for b in range(4)].index(ns)] += 1
                for b in range(4):
                    sd = (probs[a][b] * (1 - probs[a][b]) / n) ** 0.5
                    with self.subTest(drift=drift, slip=slip, a=a, b=b):
                        self.assertLessEqual(abs(counts[b] / n - probs[a][b]), 5 * sd + 1e-9)

    def test_best_success_closed_form(self):
        """One-step corridor S G: every try succeeds with q, so within t steps 1 - (1 - q)^t."""
        for drift, slip, q in (("uniform", 0.1, 0.925), ("sideways", 0.2, 0.8), ("uniform", 0.0, 1.0)):
            maze = Maze("corridor", ["SG"], slip=slip, drift=drift)
            for t in (1, 2, 5):
                with self.subTest(drift=drift, slip=slip, t=t):
                    self.assertAlmostEqual(maze.best_success(t), 1 - (1 - q) ** t, places=12)

    def test_best_success_with_trap(self):
        """S . G with a trap below the middle cell: two steps, and drift can drop the agent in the trap."""
        maze = Maze("trap_corridor", ["S.G", "#T#"], slip=0.1, drift="uniform")
        # best within 2 steps: right, right. Each move: 0.925 right, 0.025 up/left (bump), 0.025 down.
        # first move from S: down hits the wall (#) and stays. Within 2 steps only right-right works.
        self.assertAlmostEqual(maze.best_success(2), 0.925 * 0.925, places=12)
        self.assertLess(maze.best_success(50), 1.0)            # the trap below the middle cell is a real risk
        self.assertGreater(maze.best_success(50), 0.9)
        self.assertEqual(Maze("no_slip", ["S.G", "#T#"], slip=0.0).best_success(2), 1.0)


if __name__ == "__main__":
    unittest.main()
