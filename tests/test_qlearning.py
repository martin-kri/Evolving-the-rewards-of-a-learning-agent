"""Delayed rewards in qlearning.train(): every reward is paid exactly k steps after it was earned,
or at the last step of the episode if that comes first ("end": always at the last step).

train() is not changed for the test: the queue of pending rewards is replaced by a recording
version that notes, for every reward it hands out, the step of the episode and whether it was
the last step (read from train()'s own variables).
"""
import collections
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import qlearning  # noqa: E402
from gridmaze import get_maze  # noqa: E402
from rewards import RewardScheme  # noqa: E402

EVENTS = []          # filled by RecordingDeque


class RecordingDeque(collections.deque):
    made = 0

    def __init__(self, *args):
        super().__init__(*args)
        RecordingDeque.made += 1
        self.number = RecordingDeque.made             # one queue per episode; id() can be reused

    def append(self, item):
        EVENTS.append(("earned", self.number, item, None, None))
        super().append(item)

    def popleft(self):
        item = super().popleft()
        caller = sys._getframe(1).f_locals              # train()'s variables at this moment
        EVENTS.append(("paid", self.number, item, caller["t"], caller["last"]))
        return item


class TestDelayedRewards(unittest.TestCase):
    def setUp(self):
        EVENTS.clear()
        self._orig = qlearning.deque
        qlearning.deque = RecordingDeque

    def tearDown(self):
        qlearning.deque = self._orig

    def run_scheme(self, delay):
        scheme = RewardScheme(f"d{delay}", goal=10, trap=-5, wall=-1, step=-0.3, progress=0.4, delay=delay)
        qlearning.train(get_maze("dyna_9x6_3traps"), scheme, seed=3, episodes=30)
        return list(EVENTS)

    def check(self, delay):
        events = self.run_scheme(delay)
        earned = [e for e in events if e[0] == "earned"]
        paid = [e for e in events if e[0] == "paid"]
        self.assertGreater(len(earned), 100)
        # every reward is paid once, in the episode (queue) it was earned in
        self.assertEqual(sorted((e[1], e[2]) for e in earned), sorted((e[1], e[2]) for e in paid))
        last_step = {}
        for _, q, _, t, last in paid:
            if last:
                last_step[q] = t
        for _, q, (due, value, created), t, last in paid:
            self.assertEqual(due, math.inf if delay == "end" else created + delay)
            if last:
                self.assertLessEqual(t, due)          # early only because the episode ends
            else:
                self.assertEqual(t, due)              # otherwise exactly k steps after it was earned
            if q in last_step:
                self.assertLessEqual(t, last_step[q])
        # the last payment of every episode happens at its last step: nothing is left in the queue
        for q in {e[1] for e in earned}:
            self.assertIn(q, last_step)

    def test_delay_1(self):
        self.check(1)

    def test_delay_7(self):
        self.check(7)

    def test_delay_end(self):
        self.check("end")

    def test_no_queue_without_delay(self):
        self.assertEqual(self.run_scheme(0), [])


if __name__ == "__main__":
    unittest.main()
