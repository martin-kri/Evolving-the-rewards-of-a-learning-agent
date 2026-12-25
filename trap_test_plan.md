# Plan: is a weak trap penalty the reason why evolved schemes fail on bigger mazes?

Written on 26 December 2026, **before the test was run**. Whatever comes out is reported.

## Why this test

On the four other mazes at 4x, the 30 winners with a trap penalty of at least 5 learn on 91% of the seeds, the 30 weaker
ones on 35%. This only compares winners that also differ in other ways. So now we change the trap penalty itself.

Evolution could not see the problem: on the training maze a weak trap penalty is even slightly faster.

## What we change

| Version | Step cost | Trap penalty |
| --- | --- | --- |
| `unchanged` | as evolved | as evolved |
| `cost_div_k` (the step-cost rule) | divided by k | as evolved |
| `strong_trap` (**new**) | as evolved | at least 10 |
| `both` (**new**) | divided by k | at least 10 |

- 10 is the size of the goal reward. The 13 winners that already have a penalty of 10 or more keep it.
- Everything else is as in the test of the step-cost rule: the 60 winners of runs 10-29, six mazes at 1x to 4x, 20 seeds
  per winner, 500 x k episodes. The two hand-made schemes get the stronger trap penalty too (40 seeds).
- One value per winner: the mean over its seeds.

## The two tests

Paired two-sided Wilcoxon tests over the 60 winners, with Holm correction over the two. The measure is the share of seeds that learn,
averaged over **all five other mazes at 2x, 3x and 4x** (nothing left out, also not the largest maze).

- **T1:** more seeds learn with `strong_trap` than with `unchanged`.
- **T2:** more seeds learn with `strong_trap` than with `cost_div_k`.

A test holds if the corrected p is below 0.05 and the difference has the expected sign.

## What we will say

- **T1 holds:** a weak trap penalty is a cause of the failures.
- **T2 holds as well:** on other mazes, repairing the trap penalty helps more than repairing the step cost.
- **T1 holds, T2 does not:** both are causes, and we cannot say which one matters more.
- **T1 does not hold:** the stronger trap penalty does not repair the schemes, and we say so.

Also reported, without a test:
- the price on the training maze at 1x (we expect slower learning than with the evolved penalty),
- `both` together, on the training maze and on the other mazes,
- the hand-made schemes with the stronger trap penalty, because they may gain from it too.

## What we knew before

This is not a blind test. The idea comes from the data of the same 60 winners, and we had already seen this:
- **Two small trials** with the 30 winners whose trap penalty is below 5, on the four mazes at 4x (2 seeds each). With a penalty of 10,
  240 of 240 and 237 of 240 trainings learned. With 5 only 175 of 240 did, which is why we use 10.
- **The price:** on the training maze at 1x these 30 winners needed 127 episodes with a penalty of 10 (20 seeds) instead of 113.
- **The largest maze** at 2x: 68% learned instead of none (2 seeds).
- **The quick test of the code** (6 winners, 1 seed) printed 63% for `unchanged`, 71% for `cost_div_k` and 86% for `strong_trap` on
  the measure of T1 and T2.

The trainings are fixed by their seed. So 1,290 of the 53,760 new trainings (2%) repeat ones of these trials.

## Running it on the cluster

The 82,800 trainings of the step-cost test are copied first, so only the new ones are computed (about 10 to 20 minutes).

```bash
git clone -b simplified https://github.com/martin-kri/Evolving-the-rewards-of-a-learning-agent ~/rewards-simplified
cd ~/rewards-simplified
mkdir -p logs results/new
qsub -v TEST=rq2,QUICK=1 hpc/tests.pbs            # 1. try the code: tail logs/quick_rq2.log
cp results/rq2_step_cost.csv results/new/rq2.csv
qsub -v TEST=rq2 hpc/tests.pbs                    # 2. the test: tail logs/rq2.log
```

A job that stopped can be submitted again; finished trainings are kept. Until the new data are stored, `python rq2.py report`
only works with the new file: `python rq2.py report --file results/new/rq2.csv`.

## Results

(not run yet)
