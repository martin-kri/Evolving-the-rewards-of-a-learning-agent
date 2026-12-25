# The two final tests

Written on 25 December 2026, **before any of these runs were made**. Each test repeats, on data not
used so far, the main finding of a pilot study made the same day. Whatever comes out is reported.

| | RQ1 test (`ceiling.py`) | RQ2 test (`step_rule.py`) |
| --- | --- | --- |
| Question | How close does each algorithm come to the best reward schemes we know? | Does dividing the evolved step cost by the maze size repair the schemes on bigger mazes? |
| New data | 90 new evolution runs (30-59) and new seeds | winners of runs 10-29, three layouts never scaled before, new seeds |
| Computing | 30 jobs of about 30 minutes, then 1 short job | 1 job, about 10-20 minutes on 32 cores |

Seeds 30000-30199 were kept free for these tests. A training run is scored as in the rest of the
project: episodes until the average of three tests reaches 90% success, or twice the budget if that never happens.

## RQ2: the step cost and the size of the maze

**Why.** A step cost is paid on every step, and on a k times larger maze the path is k times longer,
so the same cost weighs more. The winners evolved step costs of about 0.5 to 0.7 on the small maze.
**The rule:** on a k times larger maze, divide the step cost by k.

**Pilot** (30 winners of runs 0-9, 10 seeds). On the training maze the rule saved 7% of the episodes
at 3x (23 of 30 winners, p = 0.0004) and 13% at 4x (25 of 30, p = 0.00007), but it brought the
winners only level with B1, not ahead of it. On two other mazes it raised the share of seeds that
learn from 78% to 93% (p = 0.013), while removing the step cost completely did not (77%).

**Design.**
- Schemes: the 60 winners of runs 10-29 (20 per algorithm). B1 and tuned B1 for comparison.
- Mazes at 1x, 2x, 3x and 4x, budget 500 x k episodes: the training maze; `unseen_9x7`,
  `unseen_11x8` and `unseen_12x10` (new); `unseen_7x7` and `unseen_6x8` (used in the pilot,
  secondary).
- Changes: `unchanged`, `cost_div_k` (the rule), `no_cost`. On the training maze also three that ask
  *why* it works. With w = progress weight and c = step cost, a step towards the goal pays w - c.
  - `same_net`: cost / k, but w lowered so that w - c stays as evolved.
  - `full_cost_more_net`: full cost, but w raised so that w - c is as with the rule.
  - `optimism`: no cost, and the Q-table starts at 20c, which has the same effect as a cost when every
    step pays it (it makes untried actions look good).
- Seeds: 20 per winner (30000-30019), 40 for B1 and tuned B1 (30000-30039).
- Unit: one winner (the mean over its seeds), so 60 values. 2x is only described, not tested.

**Hypotheses** (paired two-sided Wilcoxon tests, Holm correction over all four, level 0.05):
- **H1** (two tests): on the training maze, the rule needs fewer episodes than the unchanged scheme at 3x, and at 4x.
- **H2:** on the three new mazes, more seeds learn with the rule than with the unchanged scheme
  (share per winner, averaged over the mazes and 3x and 4x).
- **H3:** on the three new mazes, the rule needs fewer episodes than no step cost (each winner's
  mean divided by B1's mean on the same maze and size, averaged over mazes and sizes).

**How it will be read.**
- A hypothesis holds if its corrected p is below 0.05 and the mean difference has the predicted
  sign. The rule is supported for the training maze if both H1 tests hold, and as a general rule only if H2
  also holds. If H2 fails, we claim it for the training layout only.
- If H3 fails, "divide" has no shown advantage over "remove", and we say so.
- Prediction against B1: the rule brings the winners level with B1 on the training maze, not
  ahead of it (secondary, shown with intervals).
- Prediction for the mechanism: `same_net` gives almost no gain and `full_cost_more_net` about as
  much as the rule, meaning the reward for a step towards the goal matters more than the cost
  itself. These comparisons have no correction and are described as exploratory.

## RQ1: the distance to the best known schemes

**Why.** The three algorithms were about equal. That is only informative if we know how much better a
scheme could have been. The pilot screened 502 schemes and five of them (`reference_schemes.json`)
were judged the best on 200 seeds. The best scheme that exists is not known, so the text must say
"the best schemes we know", not "the optimum".

**Pilot** (runs 0-9, 200 seeds): reference schemes 109.5 episodes, tuned B1 113, median winner 119, B1 183.

**Design.**
- 30 new runs per algorithm (30-59), same settings as the main experiment (5000 evaluations). The
  runner now also stores every new best scheme on the way, which does not change the search.
- The 90 winners, B1, tuned B1 and the five references are trained on seeds 30000-30199 on the
  training maze.

**Hypothesis:** the median of the 90 winners is less than 15 episodes slower than the mean of
the five references. It is confirmed if the upper end of the 95% bootstrap interval (over runs within each
algorithm, and over seeds) is below 15. B1 is about 74 episodes slower, so 15 is a fifth of that.
If it is not confirmed, we report that the search stops short of the best schemes we know.

**Secondary:** the three algorithms compared pairwise (Mann-Whitney, Holm over three); the gap of each
algorithm; the best scheme after 100, 250, 500, 1000, 2500 and 5000 evaluations on fresh seeds (this may show
an algorithm that is faster even if all end at the same level).

## Commands (on the cluster, from the repository folder)

Not more than about 30 jobs per person fit in the queue, so the big array goes last.

```bash
qsub -v TEST=quick hpc/final_tests.pbs           # 1. code test, a few minutes: cat logs/final_quick.log
qsub -v TEST=rq2 hpc/final_tests.pbs             # 2. RQ2 test: tail logs/final_rq2.log
qsub -J 30-59 -v SET=single,OUT=results/final_rq1/evolution hpc/multimaze_array.pbs    # 3. after 2 has ended
ls results/final_rq1/evolution/*.json | wc -l    #    must be 90
qsub -v TEST=rq1 hpc/final_tests.pbs             # 4. RQ1 test, a few minutes: tail logs/final_rq1.log
```

A job that stopped can be submitted again; finished training runs are kept. The reports can be made again anywhere with
`python final_tests/step_rule.py report` and `python final_tests/ceiling.py report`.

Checks made before the runs: with the new options left at their defaults the learner is unchanged
(evolution run 0 repeated for 150 evaluations gives the same history for all three algorithms), and
90 randomly chosen training runs of the pilot are reproduced exactly.

## Results

All runs were complete (95,200 and 32,200 trainings, 90 evolution runs). Data and full tables:
`results/2026-12-25_final_tests/`. The tests were recomputed with separate code and gave the same numbers.

**RQ2: all four tests hold.**

| Test | Median effect [95% interval] | Winners better / worse | Holm p |
| --- | --- | --- | --- |
| H1, training maze 3x: episodes saved by the rule | 8.6% [3.4, 11.1] | 46 / 13 | 1e-7 |
| H1, training maze 4x: episodes saved by the rule | 11.0% [6.7, 14.3] | 53 / 7 | 3e-9 |
| H2, three new mazes: seeds that learn | 41% -> 58% (mean) | 40 / 4 | 8e-8 |
| H3, three new mazes: episodes saved against no step cost | 40.7% [39.3, 41.9] | 56 / 4 | 1e-10 |

What did not go as predicted, and the limits:
- **Against B1:** we predicted "level, not ahead". With the rule the winners are a little ahead of B1 on
  the training maze: 0.86, 0.87 and 0.93 times its episodes at 2x, 3x and 4x (interval at 4x 0.88-1.00).
- **Mechanism:** we predicted almost no gain for `same_net`; it saved 3.3% and 4.9%. `full_cost_more_net` saved
  6.6% and 7.6%. So the clearer signal for a good step is the larger part, not all of it. `optimism` made it worse.
- **`unseen_12x10` is a counterexample.** At 2x, 12 of 60 winners learn it with the full step cost and none
  with the rule. At 3x and 4x no scheme learns it reliably, B1 included. H2 is carried by the other two new mazes (61% -> 87%).
- **Pilot mazes (secondary):** more seeds learn (78% -> 91%, p = 5e-5), but not faster (p = 0.22).
- Tuned B1 gains from the rule as well, so it is a rule about step costs and not about evolution.

**The loss of the lead, on fresh seeds.** Unchanged winners need 0.68, 0.97, 0.94 and 1.05 [0.99, 1.12] times B1's
episodes at 1x-4x. The 1.15 found earlier at 4x (90 winners, seeds 8000-8019) was partly luck of the seeds: for these
60 winners and all 40 seeds together it is 1.09 [1.02, 1.15].

**RQ1: confirmed.** The median winner is 4.5 episodes [1.4, 7.2] slower than the five best known schemes (limit: 15) and closes
94% of B1's gap. Tuned B1 is 1.0 [-3.6, 5.5] slower. The algorithms do not differ (medians DE 116.0, MAP-Elites 114.1, random
search 116.2; all Holm p >= 0.79). The earlier small lead of DE over MAP-Elites (Holm p = 0.023) did not repeat.
After 100 evaluations DE's best scheme is better than random search's on fresh seeds (124 vs 141 episodes, p = 9e-5); from 2500
evaluations on there is no difference.

**Found afterwards (exploratory): the step cost also creates wrong incentives.** The trap-vs-goal rule, computed for the same schemes
and mazes, flags 18 pairs of winner and size on `unseen_11x8` (3x and 4x) and 26 on `unseen_12x10`. None of their 880 trainings learned.
Dividing the step cost removes all flags, and on `unseen_11x8` 57% of these trainings then learn.

## Deviations from this plan

None in the tests. Added afterwards: the trap-vs-goal check above, a textbook reference on the RQ1 seeds (242 episodes), and 60 trainings with
5000 episodes on `unseen_12x10` at 2x (seeds 31000-31004), which showed that more time does not rescue most schemes there.
