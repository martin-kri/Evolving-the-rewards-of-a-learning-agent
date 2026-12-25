# Multi-maze evolution

In the main experiment every reward scheme is scored on one maze (`dyna_9x6_3traps`), and the
evolved schemes are specialists for that maze: they beat the hand-made schemes there, but mostly
not on unseen mazes, and on the 4x bigger copy their lead over the hand-made B1 is gone. The
trap-vs-goal rule (`scaling/`) says why: the reward terms that depend on the path length (step
cost, the margin of the goal over a trap) are tuned to a path of 16 steps. Here the fitness is
measured on a **set of mazes**, so evolution has to find schemes that work across them, as in
Singh et al. (2010) and Niekum (2010), who measure fitness over a distribution of environments.

Nothing else changes: same genome and ranges, same algorithms (MAP-Elites, DE, random search),
same budget of 5000 evaluations, same output format. The 30 runs per algorithm in
`results/2026-12-03_hpc30` are the **single-maze** condition.

## The experiment (plan written on 5 Dec 2026, committed on 7 Dec 2026)

Everything in this section except "Deviations" and "How to run it" was written on 5 Dec 2026,
before we had seen any multi-maze result, and has not been changed since. It was committed on
7 Dec 2026, after the first 10 runs per algorithm of set A had been made and looked at (see
"Deviations"). Any later change is listed under "Deviations" with a reason.

### Question

**What kind of training variety makes evolved rewards transfer: different layouts, different
sizes, or both?**

### Conditions

| Condition | Set | Small-maze runs per evaluation | 2x runs (1000 episodes) | Runs per evaluation |
| --- | --- | --- | --- | --- |
| Single | `single` (existing runs, `results/2026-12-03_hpc30`) | `dyna_9x6_3traps`, seeds 0-4 | none | 5 |
| Layouts | `A` | `dyna_9x6_3traps` + 5 random mazes, 1 seed each (0-5) | none | 6 |
| Sizes | `S` | `dyna_9x6_3traps`, seeds 0-5 | `dyna_18x12_3traps`, seeds 6, 7 | 8 |
| Both | `B` | as Layouts | as Sizes | 8 |

The four conditions form a 2x2 design: Sizes and Both differ only in whether the six small runs
are on one layout or on six; Layouts and Both differ only in the 2x runs. (Single has 5 small runs
instead of 6; it is kept because it is the main experiment of the report.)

Every condition: 30 runs per algorithm (run numbers 0-29, as in Single), budget 5000 evaluations,
`--combine mean`, the default gene ranges, Python 3.11.5 on the cluster. The run number sets the
starting genomes, so run N of every condition starts from the same genomes as run N of Single.

### Tests: what is held out

| Maze | Single | Layouts | Sizes | Both | Used as |
| --- | --- | --- | --- | --- | --- |
| 1x (`dyna_9x6_3traps`) | trained | trained | trained | trained | cost of being a generalist |
| 2x (`dyna_18x12_3traps`) | held out | held out | trained | trained | reported, not a main test |
| 3x, 4x (`dyna_27x18_3traps`, `dyna_36x24_3traps`) | held out | held out | held out | held out | **main test (bigger mazes)** |
| 5 unseen random mazes (`unseen_*`) | held out | held out | held out | held out | **main test (other layouts)** |

All tests use the protocols the Single condition was already tested with, so its numbers are
reused and nothing is retrained for it:

- 3x and 4x: `scaling/archive_pick.py`, 20 fresh seeds (8000-8019), 500 episodes per size step
  (1500 at 3x, 2000 at 4x), a seed that never reaches 90% counts as 2 x episodes.
- Unseen mazes and 1x: `reevaluate.py`, 30 fresh seeds (1000-1029), 500 episodes, 1000 for a seed
  that never reaches 90%.

### Main outcomes and tests

The unit is one run: the winner of the run (best training fitness), and its mean episodes to 90%
over the test seeds.

| Outcome | Value per run |
| --- | --- |
| O1 | the winner's mean episodes on the 3x copy |
| O2 | the winner's mean episodes on the 4x copy |
| O3 | the mean over the 5 unseen random mazes of the winner's mean episodes on each |

Each multi-maze condition is compared with Single on each outcome: 3 conditions x 3 outcomes = 9
tests, two-sided Mann-Whitney U, effect size A12 (the probability that a winner of the condition
needs fewer episodes than a single-maze winner), Holm correction over the 9 tests, alpha 0.05. The
three algorithms are pooled (90 winners per condition, 30 of each algorithm in every condition),
because the question is about the training set, not the algorithm.

### Predictions (from the trap-vs-goal rule)

| | O1 (3x) | O2 (4x) | O3 (unseen layouts) |
| --- | --- | --- | --- |
| Layouts vs Single | no gain (A12 near 0.5) | no gain | faster |
| Sizes vs Single | faster | faster | no prediction |
| Both vs Single | faster | faster | faster |

- Mechanism: the Sizes and Both winners have a smaller step cost, more progress shaping and a
  larger margin of the goal at 3x and 4x than the Single winners.
- Cost: on the 1x maze the multi-maze winners are not faster than the Single winners, possibly
  slower.

How the results are read: "size variety helps on bigger mazes" if Sizes vs Single is significant
with A12 > 0.5 at both 3x and 4x; if only at 3x, it helps up to 1.5 times the largest training
size; otherwise there is no evidence that it helps. The same reading for Both on O1/O2 and for
Layouts and Both on O3. A result against a prediction is reported as it is.

### Secondary analyses (reported, not used for the main conclusion)

1. The same 9 tests per algorithm (27 tests, Holm over the 27).
2. The 2x2 contrasts: Both vs Layouts on O1/O2 (does the 2x copy help when the layouts already
   vary?) and Both vs Sizes on O3 (do varied layouts help when the sizes already vary?).
3. Two remedies with the same information (the 2x copy): the Sizes winners vs the picks from the
   single-maze maps (ME pick, RS pick in `results/2026-12-03_hpc30/scaling/archive_pick`) on O1 and
   O2. The pick uses the 2x copy after evolution, Sizes during evolution.
4. Every winner vs B1 on 3x and 4x (per winner, Mann-Whitney U over the 20 seeds, counted as
   faster / no difference / slower), as in `archive_pick.py`.
5. The cost on the 1x maze: each condition vs Single (reevaluation, 30 seeds).
6. The share of the MAP-Elites and random-search elites that learn each size (transfer test, at
   least 8 of 10 seeds), per condition.
7. The genes and the rule's margins of the winners, per condition.
8. A tuned hand-made baseline: B1 with its progress weight and step cost chosen by a grid search
   on each training set (same fitness and seeds as evolution), then tested like a winner.

### Fixed rules

- All 30 runs per algorithm and condition count. A run that crashes is run again with the same
  run number. No run is added or removed after looking at the results.
- The comparison script and the tuned B1 (secondary 8) are written after the runs; they follow
  this plan and do not change it.

### Deviations from the plan

1. **Set A, runs 0-9, were made before this plan was committed** (snapshot
   `results/2026-12-07_multimaze/A`), with the code that was on GitHub then. Their settings are the
   ones in this plan (training mazes and seeds, budget, fitness, gene ranges), and that code gives
   the same numbers as this version: the fitness of three of the winners (one per algorithm),
   recomputed with this version, is identical, and the baselines in their re-evaluation are
   identical to those of the single-maze runs. They are kept as runs 0-9 of the Layouts condition.
2. **Their re-evaluation was looked at before the commit.** On 10 runs per algorithm against
   Single: O3 (unseen layouts) A12 = 0.62, p = 0.058; no difference on the 1x, 2x and 3x mazes (3x
   with 500 episodes, not the O1 protocol); the step cost of the winners is stronger than in Single
   (median -0.78 vs -0.61). Nothing in the plan was changed after seeing this.
3. **Order:** Layouts is completed first (runs 10-29), then Sizes and Both.

### How to run it (cluster)

`hpc/multimaze_array.pbs` runs one run number per job, all three algorithms one after another
(about 30 min for A and 1 h for S and B with 8 cores). The queue accepts about 30 jobs per user, so
one set at a time.

**Step 1, Layouts (set A), runs 10-29.** Runs 0-9 are copied from the snapshot into the working
folder, so that the tests run once on all 30 runs per algorithm:

```
mkdir -p results/multimaze/A/evolution
cp results/2026-12-07_multimaze/A/evolution/*.json results/multimaze/A/evolution/
qsub -J 0-1 -v SET=A,BUDGET=200,QUICK=1,OUT=results/mm_smoke/A/evolution hpc/multimaze_array.pbs   # smoke test, a few minutes
# when both jobs are done (qstat -u $USER): 6 files in results/mm_smoke/A/evolution and no "!!" in the
# job output (logs/), then: rm -r results/mm_smoke
qsub -J 10-29 -v SET=A hpc/multimaze_array.pbs     # 20 jobs -> results/multimaze/A/evolution
# when ls results/multimaze/A/evolution/*.json | wc -l gives 90:
qsub -v DIR=results/multimaze/A hpc/reeval.pbs
qsub -v DIRS=results/multimaze/A,TAG=mm_A,STEPS=transfer+rule+analyze+archive hpc/scaling.pbs
```

**Step 2, Sizes (S) and Both (B):**

```
qsub -v SET=S hpc/multimaze_array.pbs        # runs 0-29 -> results/multimaze/S/evolution
# when ls results/multimaze/S/evolution/*.json | wc -l gives 90:
qsub -v SET=B hpc/multimaze_array.pbs
# when results/multimaze/B/evolution has 90 files: the tests (4 jobs, 32 cores each)
for S in S B; do
  qsub -v DIR=results/multimaze/$S hpc/reeval.pbs
  qsub -v DIRS=results/multimaze/$S,TAG=mm_$S,STEPS=transfer+rule+analyze+archive hpc/scaling.pbs
done
```

A job that stopped can be submitted again: finished runs are skipped (`qsub -J 7-8 -v SET=S ...`
redoes run numbers 7 and 8). If a scaling job stops at the 6 h limit, submit it again with
`RESUME=1` added to its `-v` list (it continues the transfer test where it stopped). Outputs:
`results/multimaze/<set>/{evolution,reevaluation.csv,analysis}` and
`results/scaling/{transfer,rule,archive_pick}_mm_<set>/`. Copy them back with
`rsync -avzP <user>@hpc3-login1.unitn.it:Evolving-the-rewards-of-a-learning-agent/results/ results/`.

### Analysis

```
python multimaze/compare_conditions.py --out results/multimaze/comparison    # main tests and secondary 1-7
qsub hpc/tuned_b1.pbs                       # secondary 8 on the cluster -> results/tuned_b1/ (about 15 min)
python multimaze/tuned_b1.py --report       # tuned B1 vs the winners of every condition
```

`tuned_b1.py`: grid of progress 0 to 1 x step 0 to -1 (steps of 0.1, trap -5 and wall -1 as in
B1), scored with the evolution fitness of each training set; the best per set is tested like a
winner (fresh seeds 1000-1029 on all test mazes, seeds 8000-8019 on the 3x and 4x copies). It
re-tests B1 itself on the training maze as a check against the main experiment.

## Results (13 Dec 2026)

Data: `results/2026-12-13_multimaze` (sets A, S and B, 30 runs per algorithm each, commit
a80890d, Python 3.11.5 on the cluster; runs 0-9 of set A are Giorgia's runs of 7 Dec, identical
settings) and `results/2026-12-03_hpc30` (Single). In every condition the baselines give exactly
the numbers of Single (re-evaluation 156/156, 3x/4x test 6/6), so the conditions compare directly.
All numbers: `python multimaze/compare_conditions.py --dir results/2026-12-13_multimaze`
(output in `results/2026-12-13_multimaze/comparison/`). Values are medians over the 90 winners of
their mean episodes to 90% (lower is better).

### Main tests (Holm over the 9 tests; A12 > 0.5 = faster than Single)

| | O1: 3x copy | O2: 4x copy | O3: unseen layouts |
| --- | --- | --- | --- |
| Single | 243.2 | 324.8 | 282.5 |
| Layouts (A) | 250.8 (A12 0.40, Holm p 0.10) | 326.0 (0.44, 0.63) | **268.2 (0.63, 0.022)** |
| Sizes (S) | 241.0 (0.57, 0.63) | **309.8 (0.62, 0.032)** | 299.6 (0.47, 1) |
| Both (B) | 244.0 (0.49, 1) | 312.8 (0.57, 0.63) | **268.1 (0.64, 0.011)** |

Read by the rules fixed in advance:

- **Layouts:** faster on unseen layouts (predicted); no gain on the 3x and 4x copies (predicted;
  at 3x even slower before correction, p = 0.017, not significant after).
- **Sizes:** significantly faster at 4x but not at 3x (A12 0.57, p = 0.13). The rule asked for
  both, so this is **no evidence that size variety helps on bigger mazes** by our own criterion;
  the 4x gain is reported as it is. No difference on unseen layouts (no prediction).
- **Both:** faster on unseen layouts (predicted); no gain on 3x and 4x (predicted faster: not met).
- **Mechanism:** the step cost of the winners moved as the rule predicts for Sizes (median -0.50
  vs -0.61 in Single, p = 0.001), the other way for Layouts (-0.69, p = 0.008), and Both is in
  between (-0.59). The predicted changes in progress weight (0.83 in every condition) and goal
  margin did not happen.
- **Cost on the training maze:** none for Layouts (120 vs 119 episodes) and Sizes (116); Both is
  slightly slower (121, A12 0.39, p = 0.013 before correction).

### Secondary results

- **2x2 contrasts:** Sizes is faster than Layouts at 3x and 4x (A12 0.67 and 0.68, p < 0.001) and
  Layouts faster than Sizes on unseen layouts (A12 0.64 for Layouts, p = 0.001). Adding the 2x copy
  to Layouts helps at 3x and 4x (Both vs Layouts: A12 0.60 and 0.62), adding layouts to Sizes helps
  on unseen layouts (Both vs Sizes: 0.65, p < 0.001). Each kind of variety helps in its own
  direction; in Both the two effects partly cancel on the big mazes.
- **Two remedies with the 2x copy:** a scheme picked from the single-maze maps after evolution beats
  evolving with the 2x copy in the fitness: 217 vs 241 episodes at 3x (A12 0.20) and 284 vs 310 at
  4x (A12 0.16), p < 10^-9 (picks of MAP-Elites and random search, vs the Sizes winners).
  (Note of 25 Dec 2026: the pick had 10 extra seeds per elite on the 2x copy, the Sizes fitness 2 runs
  there, so this compares how cleanly the scheme is selected, not "after" vs "during" evolution.)
- **Winners vs B1 on 3x and 4x:** no winner of any condition is faster than B1; slower than B1 at
  4x: 9 (Single), 13 (Layouts), 2 (Sizes), 9 (Both) of 90.
- **Map elites that learn the 4x copy:** a larger share in every multi-maze map (MAP-Elites: 0.32
  Single, 0.45 Layouts, 0.46 Sizes, 0.52 Both; all p < 10^-7). In number per run (counted after the
  results): 17, 19, 25 and 22.5, so only the Sizes maps hold clearly more schemes that work at 4x;
  the Layouts maps are smaller (42 vs 53 elites) and mainly lose the specialists.
- **Per algorithm:** no single per-algorithm test is significant after Holm over the 27.
- **Tuned B1 (secondary 8, `multimaze/tuned_b1.py`, `results/2026-12-13_tuned_b1`):** the grid
  picks progress 0.8 / step -0.5 for Single and Both, 0.7 / -0.5 for Sizes and 0.6 / -0.7 for
  Layouts. On the training maze the Single-tuned B1 needs 115 episodes (winners 119, B1 186), and no
  winner differs from it significantly; at 3x and 4x it is faster than most winners (228.5 and 293
  vs 243 and 325), and B1 without a step cost is still best at 4x (281.5). The Layouts-tuned B1,
  with the strongest step cost, is much slower at 3x and 4x (311 and 411; 42 and 37 winners
  significantly faster): the same step-cost effect as in the evolved winners.

### Exploratory (not in the plan, looked at after the results)

- **Picks from every map:** MAP-Elites and random-search picks beat their own winners by 20-30
  episodes at 3x and 4x in every condition, DE picks hardly (collapsed population); picks from the
  multi-maze maps are no better than picks from the single-maze maps.
- **MAP-Elites vs random search per condition:** MAP-Elites has the better training scores at every
  point of the run (after 5000 evaluations e.g. 100 vs 104 on Single, 122 vs 134 on Layouts) and
  fills more cells (43-55 vs 26-36 cells that learn), but its winners are not faster on fresh seeds
  (one exception: Both at 3x and 4x, A12 0.70, p about 0.009 before correction). Followed up by the
  budget test (`budget/README.md`): not successful.

## The training set (set A)

The original training maze plus five random mazes of different sizes, one training run each:

| Maze | Size | Shortest safe path | Traps | Seed of the run |
| --- | --- | --- | --- | --- |
| `dyna_9x6_3traps` | 9x6 | 16 | 3 | 0 |
| `train_6x6` | 6x6 | 12 | 2 | 1 |
| `train_8x6` | 8x6 | 14 | 3 | 2 |
| `train_8x8` | 8x8 | 16 | 4 | 3 |
| `train_10x8` | 10x8 | 18 | 5 | 4 |
| `train_12x8` | 12x8 | 20 | 6 | 5 |

- The random mazes come from `gridmaze.random_maze` (22% walls) and are stored as text in
  `gridmaze.LAYOUTS`, so they never change. For every size, the first seed was kept where a trap
  lies on a shortest route (the path through traps is shorter than the safe path), so the traps
  matter as in the Dyna maze. The seeds are noted next to each layout.
- Different sizes on purpose: the trap-vs-goal rule says schemes with step costs break when the
  path gets long, so evolution should see a range of path lengths.
- The original maze stays in the set, so both conditions have trained on it and the comparison
  on its scaled copies (step 3) is fair.
- Selection pressure grows with size: of 10 random reward schemes, 6 learn `train_6x6` within 500
  episodes, 2 learn `train_8x8`, 1 learns `train_10x8` and none learns `train_12x8`. The evolved
  winners of the single-maze runs learn all of them (about 100 to 270 episodes).

Five more random mazes are **never used for training** and are test mazes in `reevaluate.py`
(6x8 to 12x10, shortest paths 14 to 23): `unseen_6x8`, `unseen_7x7`, `unseen_9x7`, `unseen_11x8`,
`unseen_12x10`.

## Fitness over a set

- Every (maze, seed) pair is one training run with the normal settings (500 episodes).
- Fitness = mean over all runs of the episodes needed to reach 90% (N90), with 1000 for a run that
  never gets there. That is the same scale as the single-maze fitness, so the numbers can be
  compared and `analyze.py` (QD-score = 1000 - fitness) works unchanged.
- A maze trained for more episodes (only in set B) has its N90 scaled to the 500-episode scale
  (x 500 / episodes), so every run counts the same.
- This plain average is what the papers do: Singh et al. (2010) use the expected fitness over the
  distribution of environments, Niekum (2010) the fitness across a distribution of environments,
  Zheng et al. (2020) and Oh et al. (2020) average over lifetimes and tasks, and GERS the average
  return over its validation environments. Two alternatives are available as `--combine` (below).
- Behaviour descriptors (punishment share, feedback delay) are averaged over all runs: the
  MAP-Elites map has the same axes as before.
- The run file also stores the N90 per maze of every evaluated scheme (`per_maze`).

Cost: 6 training runs per evaluation instead of 5, measured at 1.21x the time of the single-maze
fitness (a MAP-Elites run: about 21 instead of 17 minutes on the laptop).

## Other sets

- `single`: the original experiment (one maze, seeds 0-4). Gives exactly the same results as
  `run_evolution.py` (checked, also with the Windows way of starting worker processes, and again on
  3 Dec 2026 after the gene ranges became an explicit argument).
- `A2`: set A with 2 training runs per maze (12 per evaluation, seeds 0-11). Less noise in the
  fitness (the random part shrinks by about 30%), which should reduce the winner's curse; about
  2x the cost of A (a MAP-Elites run: about 42 minutes on the laptop). For screening: A vs A2.
- `B`: set A plus the 2x copy of the training maze (`dyna_18x12_3traps`, 1000 episodes, 2 seeds).
  About 2.5x the cost. "Both" in the experiment above.
- `S`: the training maze with 6 seeds plus the same 2x entry as B (8 runs per evaluation, like B).
  About the cost of B. "Sizes" in the experiment above.

To make a new set, add an entry to `SETS` in `training_sets.py`.

## Options: `--combine` and `--variant`

`--combine` decides how the runs of one evaluation become one fitness:

| Value | Fitness | Why |
| --- | --- | --- |
| `mean` (default) | mean N90 over all runs | what the papers do; big mazes weigh more, since their N90 is larger |
| `relative` | each maze's mean N90 divided by a reference for that maze, averaged, times the mean reference (so it stays on the episode scale; at most 1000) | every maze counts the same, a 10% gain on a small maze is worth as much as on a big one |
| `worst` | the slowest maze's mean N90 | a scheme is only as good as its worst maze (robustness) |

The reference for `relative` is the median N90 of the 20 single-maze winners on each maze (fresh
seeds 7000-7004), stored in `reference_n90.json`. `python multimaze/make_reference.py` recomputes
it (a few minutes); it covers every maze of every set.

`--variant` takes the gene ranges from `variants/variant_defs.py` (e.g. `wide_progress`), as
`variants/run_variant.py` does for single-maze runs. The ranges are passed to every evaluation
(`training_sets.evaluate_on_set(..., bounds=...)`) and stored in the run file (`bounds`); nothing
is set globally, so the worker processes need no set-up on any system.

The results folder is named after the options that differ from the default:
`results/multimaze/A`, `A_worst`, `A_wide_progress`, `A_relative_wide_progress`, ... Every script
decodes the winners with the ranges stored in their run files, so `reevaluate.py` works on any of
these folders; `variants/reevaluate_variant.py --dir <folder>` also checks that the folder holds
one range only and writes `reevaluation.csv` next to the runs.

To compare many of these settings cheaply before full runs, see `screening/`, which also uses
five separate validation mazes (`valid_*`) to choose between them.

## How to run on the laptop

For tests and small checks (the experiment runs on the cluster, see above). From the repository
folder (PowerShell):

```
python multimaze/run_multimaze.py --algo mapelites --run 0 --budget 200 --quick     # smoke test, ~20 s

0..9 | ForEach-Object { python multimaze/run_multimaze.py --algo mapelites --run $_ }
0..9 | ForEach-Object { python multimaze/run_multimaze.py --algo de --run $_ }
0..9 | ForEach-Object { python multimaze/run_multimaze.py --algo random --run $_ }
python multimaze/run_multimaze.py --set S --algo de --run 0                          # another set

python reevaluate.py --runs results/multimaze/A/evolution --out results/multimaze/A/reevaluation.csv
python analyze.py --dir results/multimaze/A
```

Results go to `results/multimaze/<set>/` (ignored by git, like all of `results/`).

To compare single-maze and multi-maze winners, both have to be tested on the same mazes and seeds.
The single-maze condition (`results/2026-12-03_hpc30`) was already re-evaluated with the current
test mazes and seeds, so only the multi-maze folders need `reevaluate.py`. A quick side-by-side
look (the planned tests come from the comparison script written after the runs):

```
python variants/compare_variants.py --dirs results/2026-12-03_hpc30 results/multimaze/A results/multimaze/S results/multimaze/B
```

`compare_variants.py` prints the fresh-seed learning speed of the winners on every test maze, a
test against the first folder, the map coverage, and the winners' genes.

## First check (not a result)

One MAP-Elites and one DE run on set A with a budget of only 300 evaluations, re-evaluated on 5
fresh seeds, next to the 10 single-maze runs with the full budget of 5000 (median episodes to
learn):

| | training maze | `unseen_7x7` | `unseen_11x8` |
| --- | --- | --- | --- |
| single-maze ME (10 runs, 5000) | 105 | 125 | 345 |
| single-maze DE (10 runs, 5000) | 100 | 100 | 295 |
| multi-maze ME (1 run, 300) | 150 | 130 | 280 |
| multi-maze DE (1 run, 300) | 110 | 100 | 320 |

Only a check that everything runs: one run each, 6% of the budget, 5 seeds. The real comparison
needs the full runs (server).
