"""Short tests of the parts the results depend on. Run from the repository folder:
    python -m unittest tests/test_code.py          (a few seconds)
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evolve  # noqa: E402
from common import holm  # noqa: E402
from gridmaze import LAYOUTS, TRAIN_MAZE, Maze, get_maze, scale_layout  # noqa: E402
from qlearning import train  # noqa: E402
from rewards import HAND_MADE, TUNED, RewardScheme  # noqa: E402
from rq2 import variant  # noqa: E402
from trap_rule import best_return, wrong_incentive  # noqa: E402


def fake_batch(genomes):
    """A cheap fitness without any training: the distance to the genome (0.3, 0.3, 0.3, 0.3, 0.3)."""
    return [dict(genome=x, fitness=sum(abs(g - 0.3) for g in x), punishment_share=x[0],
                 mean_feedback_delay=x[4] * evolve.MAX_DELAY) for x in genomes]


class TestMazeAndLearning(unittest.TestCase):
    def test_maze(self):
        maze = get_maze(TRAIN_MAZE)
        self.assertEqual((maze.shortest_path, maze.dist[maze.start]), (16, 14))      # around / through the traps
        tiny = Maze("tiny", ["ST", ".G"], slip=0.0)                                  # states 0 1 / 2 3
        rng = random.Random(0)
        self.assertEqual(tiny.step(0, 0, rng), (0, True, False, False))              # up: bump, stays
        self.assertEqual(tiny.step(0, 3, rng), (1, False, False, True))              # right: trap
        self.assertEqual(tiny.step(2, 3, rng), (3, False, True, False))              # right: goal

    def test_scaling(self):
        self.assertEqual(scale_layout(["S#", "TG"], 2), ["S.##", "..##", "TT..", "TT.G"])
        for name, rows in LAYOUTS.items():
            self.assertEqual(scale_layout(rows, 1), rows)
            self.assertGreater(get_maze(name, 4).shortest_path, 3 * get_maze(name).shortest_path)

    def test_best_success(self):
        """Trap, start and goal in a row. One try: 92.5% goal, 2.5% trap, 5% stays; 10 tries (path 1 x 10)."""
        self.assertAlmostEqual(Maze("row", ["TSG"]).best_success(), 0.925 * (1 - 0.05 ** 10) / 0.95)

    def test_delay_pays_late(self):
        """The first episode is fully random (epsilon = 1), so its length L is the same for every scheme."""
        def mean_delay(delay):
            scheme = RewardScheme("only step cost", goal=0, step=-1, delay=delay)
            return train(get_maze(TRAIN_MAZE), scheme, seed=0, episodes=1)["mean_feedback_delay"]
        self.assertEqual(mean_delay(0), 0)
        L = 2 * mean_delay(1000) + 1             # all paid at the last step: waits L-1, ..., 1, 0, mean (L-1)/2
        self.assertGreater(L, 1)
        self.assertAlmostEqual(mean_delay(1), (L - 1) / L)              # all 1 step late, only the last one at once

    def test_versions_of_a_scheme(self):
        self.assertEqual(variant(TUNED, "cost_div_k", 4).step, -0.125)
        self.assertEqual(variant(TUNED, "no_cost", 4).step, 0)
        self.assertEqual(variant(TUNED, "cost_div_k", 4).progress, TUNED.progress)
        self.assertEqual(variant(TUNED, "cost_div_k", 4).trap, -5)
        self.assertEqual(variant(TUNED, "strong_trap", 4).trap, -10)
        self.assertEqual(variant(TUNED, "strong_trap", 4).step, TUNED.step)
        self.assertEqual(variant(RewardScheme("strong", trap=-15), "strong_trap", 4).trap, -15)     # stays
        self.assertEqual((variant(TUNED, "both", 4).trap, variant(TUNED, "both", 4).step), (-10, -0.125))
        only_cost = train(get_maze(TRAIN_MAZE), RewardScheme("c", goal=0, step=-1), seed=0, episodes=5)
        self.assertEqual(only_cost["punishment_share"], 1.0)

    def test_same_seed_same_result(self):
        maze = get_maze(TRAIN_MAZE)
        full = train(maze, HAND_MADE, seed=3)
        self.assertEqual(full["episodes_to_90"], 270)                   # a change in the learner shows up here
        self.assertEqual(full, train(maze, HAND_MADE, seed=3))
        early = train(maze, HAND_MADE, seed=3, stop_at_90=True)         # stopping early keeps the number
        self.assertEqual(full["episodes_to_90"], early["episodes_to_90"])


class TestSearch(unittest.TestCase):
    def test_map_elites_keeps_the_better_scheme_per_cell(self):
        seen = []                                                        # everything that was evaluated

        def batch(genomes):
            seen.extend(fake_batch(genomes))
            return seen[-len(genomes):]
        _, archive, _ = evolve.map_elites(batch, 400, seed=1)
        for cell, elite in archive.items():
            self.assertEqual(elite["fitness"], min(e["fitness"] for e in seen if evolve.cell_of(e) == cell))

    def test_de_never_gets_worse(self):
        best, pop, history = evolve.differential_evolution(fake_batch, 400, seed=1)
        curve = [h[1] for h in history]
        self.assertEqual(curve, sorted(curve, reverse=True))
        self.assertEqual(best["fitness"], min(e["fitness"] for e in pop))
        self.assertLess(best["fitness"], curve[19] / 2)                  # better than the first 20 random genomes

    def test_random_search_budget(self):
        first = []
        for search in (evolve.random_search, evolve.map_elites):
            genomes = []
            search(lambda x: genomes.extend(x) or fake_batch(x), 130, seed=1)
            self.assertEqual(len(genomes), 130)
            first.append(genomes[:100])
        self.assertEqual(first[0], first[1])                             # same start as MAP-Elites


class TestAnalysis(unittest.TestCase):
    def test_trap_rule(self):
        """From S the trap is 2 steps away and the goal 4."""
        maze = Maze("tiny", ["S.T", ".#.", "..G"])
        for step, flagged in ((-0.5, False), (-10, True)):
            s = RewardScheme("s", trap=-5, step=step)
            self.assertAlmostEqual(best_return(maze, s, "trap"), step * (1 + .95) - .95 * 5)
            self.assertAlmostEqual(best_return(maze, s, "goal"), step * (1 + .95 + .95**2 + .95**3) + .95**3 * 10)
            self.assertEqual(wrong_incentive(maze, s), flagged)

    def test_holm(self):
        for p, wanted in zip(holm([0.01, 0.04, 0.03]), (0.03, 0.06, 0.06)):     # 3 x 0.01, 2 x 0.03, not below 0.06
            self.assertAlmostEqual(p, wanted)


if __name__ == "__main__":
    unittest.main()
