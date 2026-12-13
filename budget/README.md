# Budget test: does MAP-Elites find better rewards when evaluations are scarce?

## Why

In the main experiment (5000 evaluations per run) MAP-Elites reaches better training scores than
random search, and reaches random search's final score 2-5 times sooner. On fresh seeds, however,
their winners learn equally fast: the training advantage is smaller than the noise of the five
training seeds (winner's curse). With fewer evaluations the training gap is larger, above all in
the harder Layouts set (multi-maze set A). This test asks whether a gap of that size survives
fresh seeds.

Best training score of the run winners (median of 30 runs, from the existing runs; lower is better):

| | after 1000 evaluations: ME / RS / DE | after 5000 evaluations: ME / RS / DE |
| --- | --- | --- |
| Single maze | 108 / 114 / 92 | 100 / 104 / 88 |
| Layouts (set A) | 133 / 151 / 113 | 122 / 134 / 106 |

## Plan (written on 13 Dec 2026, before any 1000-evaluation run)

Everything in this section was written before the runs and is not changed afterwards; any change
goes under "Deviations" with a reason.

### Question

**With 1000 evaluations instead of 5000, do MAP-Elites winners learn faster on fresh seeds than
random-search winners?**

### Design

- Budget 1000 evaluations, run numbers 0-29, MAP-Elites, DE and random search.
- Two training sets: the single maze (`run_evolution.py`, as in the main experiment) and Layouts
  (`multimaze/run_multimaze.py --set A`). Everything else as in the 5000-evaluation runs.
- The budget only stops the loop of each algorithm; it does not change its random numbers. So
  every 1000-evaluation run repeats exactly the first 1000 evaluations of the 5000-evaluation run
  with the same number, and its winner is the best scheme that run had found after 1000
  evaluations. (Checked on 13 Dec 2026 with 150 evaluations of run 0 of every algorithm and both
  sets: identical histories. `compare_budget.py` checks it again for every run.)

### Outcomes (unit = one run, its winner)

Fresh seeds 1000-1029 (30 seeds), 500 episodes, 1000 episodes for a seed that never reaches 90%:

| Outcome | Value per run |
| --- | --- |
| P1 (single maze) | the winner's mean episodes to 90% on the training maze |
| P2 (Layouts) | the mean over the six training mazes of set A of the winner's mean episodes |

P2 is the objective Layouts was evolved for, measured without the luck of the training seeds.

### Main tests

MAP-Elites vs random search at 1000 evaluations, on P1 and on P2: two-sided Mann-Whitney U, A12
(the probability that a MAP-Elites winner needs fewer episodes), Holm over the 2 tests, alpha 0.05.

### Predictions

- P2 (Layouts): MAP-Elites winners are faster (A12 > 0.5, significant). The training gap at 1000
  evaluations (133 vs 151) is large.
- P1 (single maze): at most a small difference, not expected to be significant. The training gap
  (108 vs 114) is barely larger than at 5000 evaluations (100 vs 104), where it disappeared on
  fresh seeds.
- DE (secondary, no test of its own in the main family): DE has the best training scores at 1000
  evaluations and is almost converged there (92 vs 88 at 5000). We expect DE winners to be at
  least as fast as MAP-Elites winners on fresh seeds, as at 5000 evaluations on the single maze.

How the results are read: "with a tight budget MAP-Elites finds better rewards than random
search" if P2 is significant with A12 > 0.5 (on the single maze as well if P1 is too). Otherwise:
"at 1000 evaluations the training advantage of MAP-Elites is also lost to the noise of the
training seeds". A result against a prediction is reported as it is.

### Secondary analyses (reported, not used for the main conclusion)

1. All pairs (ME-RS, DE-ME, DE-RS) at 1000 evaluations on P1 and P2, Holm over the 6 tests.
2. The same 6 tests at 5000 evaluations (the existing runs; P2 needs the Layouts winners
   re-evaluated on the five other training mazes).
3. Winner's curse: fresh-seed score minus training score, per algorithm, budget and set.
4. What the extra 4000 evaluations buy: the 1000 and 5000 winners of the same run number
   (Wilcoxon signed-rank), per algorithm.
5. Layouts: MAP-Elites vs random search on the unseen random mazes (O3) and on the 1x maze, at
   both budgets.

### Fixed rules

- All 30 runs per algorithm and set count; a run that crashes is run again with the same number.
- If the check of identical histories fails for any run, the cause is found before any test is
  read.

### Deviations from the plan

None so far.

## Results (13 Dec 2026)

Data: `results/2026-12-13_budget1000` (single maze and Layouts, 30 runs per algorithm,
Python 3.11.5 on the cluster) and the 5000-evaluation runs (`results/2026-12-03_hpc30`,
`results/2026-12-13_multimaze/A`, whose winners were also re-evaluated on the five other training
mazes of set A for P2). Check passed: all 180 runs repeat exactly the first 1000 evaluations of the
5000-evaluation run with the same number. All numbers:
`python budget/compare_budget.py --single-1000 results/2026-12-13_budget1000/single --a-1000 results/2026-12-13_budget1000/A --a-5000 results/2026-12-13_multimaze/A`
(output in `results/2026-12-13_budget1000/comparison/`).

### Main tests (1000 evaluations; A12 > 0.5 = MAP-Elites faster)

| | MAP-Elites | random search | A12 | Holm p | prediction |
| --- | --- | --- | --- | --- | --- |
| P1: single maze | 130.5 | 120.8 | 0.32 | 0.035 | no clear difference: **not met, MAP-Elites slower** |
| P2: Layouts (6 training mazes) | 170.2 | 167.4 | 0.50 | 0.97 | MAP-Elites faster: **not met** |

By the rule fixed in advance the test is **not successful**: with 1000 evaluations the training
lead of MAP-Elites is also lost on fresh seeds, and on the single maze it reverses.

### Secondary results

- **DE** (predicted: at least as fast as MAP-Elites; met): at 1000 evaluations DE beats MAP-Elites
  on both sets (A12 0.80 single maze, 0.78 Layouts) and random search on Layouts (A12 0.78), all
  significant after Holm over the 6 pairs. At 5000 evaluations DE beats random search on Layouts
  (A12 0.80) and MAP-Elites on the single maze (A12 0.70); MAP-Elites vs random search on Layouts:
  A12 0.64, p = 0.07.
- **Winner's curse** (fresh-seed minus training score, median, single maze at 1000 evaluations):
  MAP-Elites 108 -> 130.5 (+19), DE 92 -> 117.5 (+26), random search 114 -> 120.8 (+6). Selecting
  and mutating around good scores also fits the luck of the five training seeds; random search does
  not build on its luck.
- **What the extra 4000 evaluations buy:** most for MAP-Elites (Layouts 170 -> 156, p < 0.001;
  single maze 130.5 -> 124, p = 0.04), little for random search (167 -> 164 and 121 -> 120, n.s.).
- **Layouts on unseen mazes at 1000 evaluations:** MAP-Elites slower than random search (304 vs
  281, A12 0.34, p = 0.03 before correction); no difference at 5000.

## How to run it (cluster)

`hpc/multimaze_array.pbs` runs one run number per job, all three algorithms (about 5 min per job).
`SET=single` uses `run_evolution.py`. One set at a time (the queue accepts about 30 jobs):

```
git pull
qsub -v SET=single,BUDGET=1000,OUT=results/budget1000/single/evolution hpc/multimaze_array.pbs
# when ls results/budget1000/single/evolution/*.json | wc -l gives 90:
qsub -v SET=A,BUDGET=1000,OUT=results/budget1000/A/evolution hpc/multimaze_array.pbs
# when results/budget1000/A/evolution has 90 files: the re-evaluations (4 jobs)
T=train_6x6+train_8x6+train_8x8+train_10x8+train_12x8
qsub -v DIR=results/budget1000/single hpc/reeval.pbs
qsub -v DIR=results/budget1000/A hpc/reeval.pbs
qsub -v DIR=results/budget1000/A,MAZES=$T,CSV=reevaluation_train.csv hpc/reeval.pbs
qsub -v DIR=results/multimaze/A,MAZES=$T,CSV=reevaluation_train.csv hpc/reeval.pbs
```

Logs: `logs/mm_<set>_<algo>_run<N>_b1000.log` and `logs/reeval_<folder>.log`. Copy back with

```
H=<user>@hpc3-login1.unitn.it:Evolving-the-rewards-of-a-learning-agent
rsync -avzP $H/results/budget1000 results/
rsync -avzP $H/results/multimaze/A/reevaluation_train.csv results/multimaze/A/
```

Then, on the laptop: `python budget/compare_budget.py --out results/budget1000/comparison`.
