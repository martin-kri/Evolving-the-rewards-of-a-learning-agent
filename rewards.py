"""Reward schemes: what the environment pays for each event, and when.

All schemes use goal = +10 so they can be compared directly. For tabular Q-learning
that starts from all-zero Q-values, only the ratios between the rewards matter.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardScheme:
    name: str
    goal: float = 10.0      # reaching the goal (ends the episode)
    trap: float = 0.0       # stepping into a trap (ends the episode)
    wall: float = 0.0       # bumping into a wall or the edge
    step: float = 0.0       # every step (a step cost if negative)
    progress: float = 0.0   # paid for every step closer to the goal, taken back for every step away
    delay: int = 0          # every reward arrives this many steps later (0 = at once)


# The names "B1" and "tunedB1" are the ones used in the result files.
# Written by hand before any evolution:
HAND_MADE = RewardScheme("B1", trap=-5, wall=-1, progress=0.1)
# The same with the best progress weight and step cost of a grid of 121 (tune_handmade.py):
TUNED = RewardScheme("tunedB1", trap=-5, wall=-1, progress=0.8, step=-0.5)
