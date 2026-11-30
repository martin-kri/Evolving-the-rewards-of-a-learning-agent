# E2: double-budget retest of the transfer-test failures (29 Nov 2026)

Every evolved scheme that failed a size at 3x or 4x in the transfer test
(`results/2026-11-26_scaling/scaling/transfer_all`), retrained with twice the episodes
(1000 x size instead of 500 x size), same 10 seeds (6000-6009). 893 scheme-size pairs,
8,930 training runs. Made with `scaling/retest.py` (all runs 0-9), Python 3.13.13, on one PC.

| File | Contents |
| --- | --- |
| `retest.csv` | One row per training run, same columns as `transfer.csv` |
| `analysis.txt` | The output of `python scaling/retest.py --analyze --csv results/2026-11-29_e2_retest/retest.csv` |

Main result: with twice the episodes, 68% of the "too slow" failures learn (536 of 784), but only
16% of the "trap is better" ones (17 of 109); Fisher's exact test p = 2.5e-26. With feedback
delays under 20 steps the rule works as a necessary condition (1 of 68 learns); with delays of
20 to 30 steps it does not (16 of 41), because a tabular learner cannot credit a reward that
arrives about 30 steps after the move that earned it. 119 "too slow" pairs do not learn with any
seed: much milder trap and step penalties than the ones that recover (too little feedback).
See `scaling/README.md`.
