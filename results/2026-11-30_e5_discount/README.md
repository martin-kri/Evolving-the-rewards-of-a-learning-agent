# E5: the discount factor (30 Nov 2026)

The 30 winners of `results/2026-11-26_scaling`, each with progress 0.1 and a step penalty of
-0.5, -0.6, -0.7, -0.8 or -1.0 (other genes unchanged), trained on the 2x and 3x mazes at
gamma 0.90, 0.95 and 0.99, 10 seeds (6000-6009), 500 x size episodes: 9,000 training runs.
Made with `scaling/discount.py` (defaults), Python 3.13.13, on one PC.

| File | Contents |
| --- | --- |
| `predictions.csv` | The rule's prediction for every variant, size and gamma (computed before training) |
| `discount.csv` | One row per training run, with the rule's prediction |
| `run_info.json` | Python version, start time and options |
| `analysis.txt` | The output of `python scaling/discount.py --analyze --csv results/2026-11-30_e5_discount/discount.csv` |

Main results:
- Where the rule says a trap (or the time limit) is the best ending, not one variant learned
  (0 of 363 variant-size-gamma cells); where it says the goal is best, 376 of 537 did (70%).
- A higher gamma also slows learning: where the goal is best, 88% learn at 0.90, 66% at 0.95,
  52% at 0.99, and no variant starts learning at a higher gamma.
- On top of that: of the variants that learn at 0.90 and whose prediction flips to "trap", all
  stop learning (15 of 15 at 0.95, 30 of 30 at 0.99), against 29% and 39% of the variants whose
  prediction stays "goal" (Fisher p = 5e-8 and 4e-11).
- The 24 variants whose prediction flips the other way (to "goal" at a higher gamma) still do
  not learn: the rule is necessary, not sufficient.
See `scaling/README.md`.
