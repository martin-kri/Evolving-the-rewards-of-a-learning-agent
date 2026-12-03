"""Genome decoding with gene ranges (evolve.py, variants/variant_defs.py)."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "variants")):
    if p not in sys.path:
        sys.path.insert(0, p)

import evolve  # noqa: E402
import variant_defs  # noqa: E402
from gridmaze import get_maze  # noqa: E402
from qlearning import train  # noqa: E402

GENOME = [0.25, 0.5, 0.75, 0.4, 0.5]


class TestDecode(unittest.TestCase):
    def test_default_ranges(self):
        s = evolve.decode(GENOME)
        self.assertEqual((s.goal, s.trap, s.wall, s.step, s.progress, s.delay), (10.0, -15.0, -2.5, -0.25, 0.4, 15))   # low + x * (high - low)
        self.assertEqual(evolve.decode([0, 0, 0, 0, 0]).trap, -20.0)
        self.assertEqual(evolve.decode([2, -1, 1, 1, 1]).trap, 0.0)                 # clipped to [0, 1]

    def test_custom_ranges(self):
        b = variant_defs.bounds_of("wide_x2")
        s = evolve.decode(GENOME, bounds=b)
        self.assertEqual((s.trap, s.wall, s.step, s.progress, s.delay), (-30.0, -5.0, -0.5, 0.8, 15))
        self.assertEqual(evolve.decode(GENOME, bounds=variant_defs.bounds_of("no_progress")).progress, 0.0)
        # the defaults are untouched by decoding with other ranges
        self.assertEqual(evolve.decode(GENOME), evolve.decode(GENOME, bounds=None))

    def test_defaults_are_read_only(self):
        with self.assertRaises(TypeError):
            evolve.DEFAULT_BOUNDS["trap"] = (-40.0, 0.0)
        with self.assertRaises(AttributeError):
            evolve.DEFAULT_BOUNDS.clear()

    def test_decode_run_uses_the_stored_ranges(self):
        b = variant_defs.bounds_of("wide_x4")
        run = dict(best=dict(genome=GENOME), bounds=json.loads(json.dumps(evolve.bounds_to_json(b))))
        self.assertEqual(evolve.decode_run(run), evolve.decode(GENOME, bounds=b))
        old_file = dict(best=dict(genome=GENOME))                                   # no "bounds": defaults
        self.assertEqual(evolve.decode_run(old_file), evolve.decode(GENOME))
        other = [0.1, 0.2, 0.3, 0.4, 0.5]
        self.assertEqual(evolve.decode_run(run, other, name="x"), evolve.decode(other, name="x", bounds=b))

    def test_bounds_of_runs(self):
        wide = dict(bounds=evolve.bounds_to_json(variant_defs.bounds_of("wide_x2")))
        self.assertEqual(variant_defs.bounds_of_runs([wide, wide]), {g: tuple(v) for g, v in wide["bounds"].items()})
        self.assertEqual(variant_defs.bounds_of_runs([{}, dict(bounds=evolve.bounds_to_json())]),
                         dict(variant_defs.DEFAULT_BOUNDS))                         # old and new default files
        with self.assertRaises(SystemExit):
            variant_defs.bounds_of_runs([wide, {}])

    def test_evaluate_with_ranges(self):
        maze = get_maze("dyna_9x6_3traps")
        b = variant_defs.bounds_of("wide_x2")
        ev = evolve.evaluate(GENOME, maze, seeds=(0, 1), bounds=b, episodes=60)
        scheme = evolve.decode(GENOME, bounds=b)
        n90 = [train(maze, scheme, s, episodes=60)["episodes_to_90"] for s in (0, 1)]
        self.assertEqual(ev["n90"], [n if n is not None else 120 for n in n90])     # penalty = 2 x episodes

    def test_penalty_is_twice_the_episodes(self):
        """20 episodes give only 2 tests (every 10), fewer than the 3 the 90 % rule averages over,
        so no scheme can learn: every seed gets the penalty 2 x 20 = 40 (1000 with 500 episodes)."""
        ev = evolve.evaluate(GENOME, get_maze("dyna_9x6_3traps"), seeds=(0, 1), episodes=20)
        self.assertEqual(ev["n90"], [40, 40])
        self.assertEqual(ev["fitness"], 40)
        self.assertEqual(evolve.PENALTY, 1000)

if __name__ == "__main__":
    unittest.main()
