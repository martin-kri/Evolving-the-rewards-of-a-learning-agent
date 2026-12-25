"""Tune the hand-made scheme: which progress weight and step cost are best on the training maze?

A person who tunes the scheme by hand would try other values for these two. We try all 121 pairs of
progress 0, 0.1, ..., 1 and step 0, -0.1, ..., -1 (trap, wall and delay stay as they are) and score
them exactly like evolution does (same maze, same 5 seeds). So the evolved winners can be compared
with a fair hand-tuned scheme. The best pair is TUNED in rewards.py.

    python tune_handmade.py         # a few seconds, saves results/new/tuning_grid.csv
"""
import csv
import multiprocessing as mp
import os
from dataclasses import replace

from evolve import EVAL_SEEDS, PENALTY
from gridmaze import TRAIN_MAZE, get_maze
from qlearning import train
from rewards import HAND_MADE

MAZE = get_maze(TRAIN_MAZE)
OUT = "results/new/tuning_grid.csv"


def _score(pair):
    progress, step = pair
    scheme = replace(HAND_MADE, progress=progress, step=step)
    n90 = [train(MAZE, scheme, s, stop_at_90=True)["episodes_to_90"] for s in EVAL_SEEDS]
    learned = sum(n is not None for n in n90)
    fitness = sum(PENALTY if n is None else n for n in n90) / len(n90)
    return progress, step, fitness, learned


if __name__ == "__main__":
    pairs = [(p / 10, -s / 10) for p in range(11) for s in range(10, -1, -1)]
    with mp.Pool() as pool:
        rows = pool.map(_score, pairs)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        csv.writer(f).writerows([["progress", "step", "fitness", "learned"]] + rows)
    progress, step, fitness, _ = min(rows, key=lambda row: row[2])
    before = next(row[2] for row in rows if row[:2] == (0.1, 0.0))
    print(f"best: progress {progress}, step {step}, fitness {fitness} (hand-made scheme: {before})")
