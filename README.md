# Evolving the rewards of a learning agent

Bio-Inspired Artificial Intelligence project: Can Quality-Diversity evolution (MAP-Elites) discover a diverse archive of intrinsic reward functions that significantly improve reinforcement learning sample efficiency compared to hand-crafted rewards?

## Idea

A tabular Q-learning agent learns to cross a small maze with walls and traps. Instead of
hand-designing its rewards, we evolve them. MAP-Elites (Lecture 12) searches over reward schemes
(how much the goal, traps, wall bumps, steps and progress are worth, and how late the feedback
arrives). Every cell of the map keeps the scheme that teaches fastest for one "teaching style":
how much of the feedback is punishment, and how delayed it is.

The biological inspiration: evolution decided what animals find rewarding or painful, and
Skinner's operant conditioning describes how they learn from those signals during a lifetime.
Here the outer loop (evolution) designs the rewards, the inner loop (Q-learning) learns from them.

We compare the evolved map with our own hand-made 2x2 baseline (reward vs reward + punishment,
immediate vs delayed) and with reward schemes from textbooks and benchmark papers.


## Status

- [x] Maze environment, tabular Q-learning agent, baseline reward schemes, experiment runner
- [x] Final training maze: Sutton & Barto's 9x6 Dyna Maze with 3 traps (`dyna_9x6_3traps`)
- [x] Stable N90 metric (moving average over the last 3 tests)
- [x] MAP-Elites and Differential Evolution over reward schemes (`evolve.py`, `run_evolution.py`)
- [x] Re-evaluation on fresh seeds and unseen mazes, statistics and plots (`reevaluate.py`, `analyze.py`)
- [x] Full experiment: 10 MAP-Elites + 10 DE + 10 random-search runs on the UniTN HPC cluster (`hpc/`, results in `results/2026-12-01_hpc/`)
- [x] 30 runs per algorithm, re-evaluation and all scaling analyses (transfer, rule, archive, E2, E5) on the cluster (`results/2026-12-03_hpc30/`)
- [x] Multi-maze experiment: which training variety (layouts, sizes, both) makes evolved rewards transfer; plan in `multimaze/README.md`, runs with `hpc/multimaze_array.pbs`, 30 runs per algorithm for sets A, S and B (10-13 Dec 2026), comparison with `multimaze/compare_conditions.py`; results in `multimaze/README.md`
- [x] Budget test: MAP-Elites vs random search with 1000 instead of 5000 evaluations; plan in `budget/README.md`. Done 13 Dec 2026: not successful (on fresh seeds MAP-Elites was not faster than random search, on the single maze slower; DE was fastest)
- [x] Tuned-B1 baseline (multi-maze plan, secondary analysis 8): `multimaze/tuned_b1.py`, `hpc/tuned_b1.pbs`. B1 with progress and step cost tuned on a 121-point grid is as fast as the evolved winners on the training maze
- [x] Snapshots of the multi-maze, budget and tuned-B1 results (`results/2026-12-13_*`)
- [x] Review of the whole project (25 Dec 2026): two research questions, several claims corrected ("Current direction" below)
- [x] Two final tests, one per research question (25 Dec 2026): both confirmed, see `final_tests/README.md`
- [ ] Report: new two-question draft (4 pages)

## Current direction (25 Dec 2026)

The report is built around **two research questions**:

1. **RQ1:** Does evolution find better reward schemes than hand-made ones, and does the search
   algorithm matter?
2. **RQ2:** Do these schemes keep their advantage when the maze grows, and if not, why?

**Answers after the two final tests** (planned before the runs, new runs and seeds; `final_tests/README.md`):

- **RQ1:** evolution beats the untuned hand-made scheme (116 vs 186 episodes) and ends 4.5 episodes [1.4, 7.2] from the best schemes we
  know; a tuned hand-made scheme is just as good, and the algorithms do not differ (DE's earlier small lead did not repeat).
- **RQ2:** the lead disappears on bigger copies of the training maze, and on other mazes fewer seeds learn (91% at 1x, 63% at 4x). The main cause is the
  step cost. Dividing it by the maze size saves 9% (3x) and 11% (4x) of the episodes and raises the share of seeds that
  learn on three new mazes from 41% to 58%; removing it breaks learning there. Exception: `unseen_12x10`.

Everything done before (three questions, unseen mazes, discount factor, archive test, multi-maze and
budget experiments) stays in this repository and in the archive branch
`archive/2026-12-25-full-project`. A review that recomputed the main results from the raw data
confirmed the numbers, but corrected how some of them were read:

- **Bigger mazes:** the winners do not only lose their lead over B1. On the same 20 seeds
  (8000-8019) at every size, their episodes relative to B1 are 0.65 at 1x, 0.97 at 2x, 0.96 at 3x and
  **1.15 at 4x** (95% interval 1.04-1.25); at 4x 88 of 90 winners have a higher mean than B1.
  (Fresh seeds later gave 1.05 [0.99, 1.12] at 4x; both seed sets together 1.09 [1.02, 1.15].)
- **The archive's advantage is not its diversity.** Every scheme picked from a MAP-Elites or
  random-search map has delay 0, and checking only the five elites with the best training fitness on
  the 2x copy gives practically the same picks (medians within 2 episodes at 3x and 4x). The gain
  comes from testing a few good candidates again.
- **"The archive beats evolving on the bigger maze" is not a fair statement:** the pick used 10 extra
  seeds per elite on the 2x copy, evolution with the 2x copy only 2 of its 8 runs per evaluation.
  The comparison shows the effect of a cleaner final selection, not "after" against "during" evolution.
- **Trying elites on the bigger maze** (as in Cully et al., 2015; exploratory): 10 trials in the order
  of training fitness find schemes about 5% (3x) and 8% (4x) faster than the MAP-Elites winner, less than
  the trials cost. Choosing the trials with a
  model of the map adds almost nothing, and random search's archive does not differ significantly from MAP-Elites'.
- **The trap-vs-goal rule** is reliable only for delays under 20 steps: there all 194 flagged
  scheme-size pairs failed. With longer delays 15 of 154 flagged pairs learned, so it is not a
  necessary condition in general. It explains 11% of the failures and does not explain why the
  winners get slower (it never flags a winner).
- **E5 (discount factor)** is weaker evidence than stated below: the variants whose verdict flips also
  have stronger step costs and larger mazes. At equal step cost and size about 50% and 66% of the
  variants without a flip stop learning too (not 30% and 45%).

## Quick start

Python 3.10+. The agent and the evolution use only the standard library; numpy, scipy and
matplotlib are needed for the statistics and the plots.

```
pip install -r requirements.txt
python run_baselines.py --quick
python -m unittest -v            # tests of the reward timing, the drift, the gene ranges and the rule (~5 s)
```

Full experiment, in this order:

```
python run_evolution.py --algo mapelites --run 0 --budget 200 --quick   # smoke test, ~30 s
0..9 | ForEach-Object { python run_evolution.py --algo mapelites --run $_ }   # PowerShell
0..9 | ForEach-Object { python run_evolution.py --algo de --run $_ }
0..9 | ForEach-Object { python run_evolution.py --algo random --run $_ }   # non-evolutionary baseline
python plot_archive.py results/evolution/mapelites_run0.json
python reevaluate.py --runs results/evolution --seeds 30
python analyze.py
```

### On the UniTN HPC cluster (PBS)

The cluster uses PBS (`qsub`), queue `shortCPUQ` (max 6 h per job). Jobs must never run on the
login node. All scripts are in `hpc/` and are submitted from the repository folder:

```
bash hpc/setup.sh                              # once: Python 3.11 module + venv ~/venv-rewards
qsub hpc/test.pbs                              # smoke test, ~20 s
qsub -v ALGO=mapelites hpc/evolve_array.pbs    # job array, run seeds 0..9, 8 cores each
qsub -v ALGO=de        hpc/evolve_array.pbs
qsub -v ALGO=random    hpc/evolve_array.pbs
qsub hpc/reeval.pbs                            # reevaluate.py (30 fresh seeds) + analyze.py, 32 cores
qsub -v QUICK=1 hpc/scaling.pbs                # smoke test of the scaling analyses, ~5-10 min
qsub hpc/scaling.pbs                           # transfer test, rule, scaling analysis, archive test, E2, E5 (~1-2 h)
qstat -t -u $USER                              # status of every run
```

`hpc/scaling.pbs` runs the scaling analyses on the HPC runs (`results/2026-12-01_hpc`) in order and
writes `results/scaling/{transfer,rule,archive_pick}_hpc/`, `results/e2_retest_hpc/` and
`results/discount_hpc/`; `qsub -v STEPS=e2+e5 hpc/scaling.pbs` runs only some steps, `RESUME=1`
continues after a stop, `STEPS=...+drift+noprog` adds the drift test and the no-progress transfer.
Copy the results back from the laptop with `rsync -avzP <user>@hpc3-login1.unitn.it:Evolving-the-rewards-of-a-learning-agent/results/scaling/ results/scaling/`
(and the same for `results/e2_retest_hpc` and `results/discount_hpc` into `results/`).

Variants and other budgets: `qsub -v ALGO=de,VARIANT=wide_x2 hpc/evolve_array.pbs`,
`qsub -v ALGO=de,BUDGET=2000 hpc/evolve_array.pbs`. Normal runs go to `results/hpc/evolution/`,
variant runs to `results/variants/<variant>/evolution/`; copy them back with
`scp -r <user>@hpc3-login1.unitn.it:~/Evolving-the-rewards-of-a-learning-agent/results/hpc results/`
(and `.../results/variants results/` for variants). More run seeds: `qsub -J 10-29 -v ALGO=de hpc/evolve_array.pbs`
(the `-J` on the command line replaces the script's `0-9`).

Every run file stores its gene ranges (`bounds`) and the Python version (`python`). A genome is
decoded with the ranges of its own run file (`evolve.decode_run`), so variant runs need no special
handling in any script. Python 3.12+ sums floats differently from 3.11; this can flip rare ties
between Q-values, so the same run seed gives a slightly different run on the two versions (both
are valid runs, but do not mix versions inside one experiment).

**30 runs per algorithm** (done on 3 Dec 2026, snapshot `results/2026-12-03_hpc30`). Runs 0-9 are
the snapshot `results/2026-12-01_hpc`; runs 10-29 go to a new folder, then the re-evaluation and the
scaling analyses run on all 30:

```
mkdir -p results/hpc30/evolution
cp results/2026-12-01_hpc/evolution/*_run[0-9].json results/hpc30/evolution/
qsub -J 10-29 -v ALGO=mapelites,OUT=results/hpc30/evolution hpc/evolve_array.pbs
qsub -J 10-19 -v ALGO=de,OUT=results/hpc30/evolution hpc/evolve_array.pbs
# when these are done (qstat -u $USER):
qsub -J 20-29 -v ALGO=de,OUT=results/hpc30/evolution hpc/evolve_array.pbs
qsub -J 10-29 -v ALGO=random,OUT=results/hpc30/evolution hpc/evolve_array.pbs
# when ls results/hpc30/evolution/*.json | wc -l gives 90:
qsub -v DIR=results/hpc30 hpc/reeval.pbs                     # re-evaluation of all 90 winners + analyze.py
qsub -v DIRS=results/hpc30,TAG=hpc30 hpc/scaling.pbs          # transfer, rule, analysis, archive, E2, E5
```

The queue accepts only about 30 jobs per user at a time (every run of an array counts), hence the
arrays in two rounds. The scaling job took about 3.5 h with 32 cores (transfer test 1 h 45 min,
E2 1 h 20 min); if it ever stops at the 6 h limit, submit it again with `RESUME=1` and the missing
`STEPS`. The outputs are `results/hpc30/{reevaluation.csv,analysis/}` and the folders with the tag
`hpc30` in `results/scaling/`, `results/e2_retest_hpc30/`, `results/discount_hpc30/`.

Always pass `--workers $NCPUS` on the cluster: the default (`os.cpu_count()`) counts every core of
the node, not the ones PBS assigned, and would overload a shared node. Job names must not contain
personal information (UniTN HPC usage conditions, 6.3).

**Multi-maze experiment** (planned on 5 Dec 2026): `hpc/multimaze_array.pbs`, one set at a time:
first set A runs 10-29 (`qsub -J 10-29 -v SET=A hpc/multimaze_array.pbs`, after copying runs 0-9
into the working folder), then `S` and `B`; the commands, the plan and the tests are in
`multimaze/README.md`.

**Budget test** (planned on 13 Dec 2026): the same script with `SET=single` or `SET=A` and
`BUDGET=1000`; the commands and the plan are in `budget/README.md`.

## Files

| File | What it does |
| --- | --- |
| `gridmaze.py` | The maze, built from text (walls, traps, slipping, shortest paths); named layouts in `LAYOUTS` and `random_maze()` |
| `rewards.py` | `RewardScheme` (goal, trap, wall, step, progress, delay) and `baseline_schemes()` |
| `qlearning.py` | Tabular Q-learning (`train`) with fixed settings in `DEFAULTS`, and the metrics |
| `run_baselines.py` | Runs mazes x schemes x seeds in parallel, saves CSVs and plots to `results/` |
| `evolve.py` | Reward genome (5 genes, goal fixed at +10), fitness, behaviour descriptors, MAP-Elites, Differential Evolution and random search |
| `run_evolution.py` | One search run (`--algo mapelites`, `de` or `random`, plus a run seed) from the command line, saved to `results/evolution/<algo>_run<N>.json` |
| `hpc/` | PBS scripts for the UniTN HPC cluster: environment setup, smoke test, job array of search runs, re-evaluation + analysis |
| `plot_archive.py` | Heatmap of a MAP-Elites archive (fitness or a gene value per cell) |
| `reevaluate.py` | Retrains the evolved winners and the baselines on 30 fresh seeds, on the training maze and on unseen mazes |
| `variants/`, `figures/`, `multimaze/`, `scaling/`, `screening/` | Side experiments and figures, each with its own README |
| `analyze.py` | Summary tables, Mann-Whitney U tests with Holm correction (one test per evolved scheme), Vargha-Delaney A12, quality-diversity metrics (cells filled, QD-score), boxplots, convergence curves |
| `tests/` | Unit tests (`python -m unittest -v`): delayed-reward timing in `train()`, drift probabilities and `best_success()`, gene ranges and decoding, `scaling/rule.py` against a brute-force search |

## Mazes

Written as text rows: `.` free, `#` wall, `T` trap, `S` start, `G` goal. Stepping into a trap ends
the episode; bumping into a wall leaves the agent in place; with 10% probability the agent drifts
(slips): its move is replaced by a random one of the 4 directions. The lecture's sideways style
(80% intended, 10% to each side) and other drift levels are options (`get_maze(name, slip, drift)`,
used in step 6, `scaling/README.md`).

| Name | Size | Shortest safe path | Origin |
| --- | --- | --- | --- |
| `lava_7x5` | 7x5 | 8 | DeepMind AI Safety Gridworlds, lava world |
| `dyna_9x6` | 9x6 | 14 | Sutton & Barto, Dyna Maze (Example 8.1) |
| `dyna_9x6_2traps` | 9x6 | 16 | Dyna Maze + 2 traps (ours) |
| `dyna_9x6_3traps` | 9x6 | 16 | Dyna Maze + 3 traps (ours) |
| `maze_8x8` | 8x8 | 14 | ours |
| `maze_10x10` | 10x10 | 18 | ours |
| `dyna_18x12_3traps` | 18x12 | 31 | `dyna_9x6_3traps` scaled x2 (every cell a 2x2 block) |
| `dyna_27x18_3traps` | 27x18 | 45 | `dyna_9x6_3traps` scaled x3 (every cell a 3x3 block) |
| `train_6x6` ... `train_12x8` | 6x6 to 12x8 | 12 to 20 | random mazes, training set of `multimaze/` |
| `unseen_6x8` ... `unseen_12x10` (5 mazes) | 6x8 to 12x10 | 14 to 23 | random mazes, never used for training (test) |
| `valid_7x6` ... `valid_13x9` (5 mazes) | 7x6 to 13x9 | 15 to 26 | random mazes, never used for training; only for choosing between configurations (`screening/`) |

The scaled copies keep the layout of the training maze and change only its size, so they separate
"the maze is bigger" from "the maze is different". `scale_layout(rows, k)` makes them (walls and traps
become k x k blocks; S and G stay single cells at the same relative position), and
`scale_layout_proportional(rows, H, W)` scales to any size by mapping coordinates proportionally.
Bigger mazes need more episodes: re-evaluate them with `--episodes 1500`.

## Reward schemes

All schemes pay +10 for the goal. For tabular Q-learning starting from all-zero Q-values, only the
ratios between rewards matter.

| Field | Meaning |
| --- | --- |
| `goal` | reaching the goal (ends the episode) |
| `trap` | stepping into a trap (ends the episode) |
| `wall` | bumping into a wall or the edge |
| `step` | every step (negative = step cost) |
| `progress` | +w per step closer to the goal, -w per step away, 0 when standing still |
| `delay` | `0` = immediate; `k` = each reward arrives k steps later; `"end"` = all rewards summed and paid at the last step |
| `minigrid_goal` | goal pays 10 x (1 - 0.9 x t / time limit), as in MiniGrid |

Baselines in `baseline_schemes()`:

| Scheme | Goal | Trap | Wall | Step | Progress | Delay | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `A1_immediate_reward_only` | +10 | 0 | 0 | 0 | 0.1 | 0 | ours |
| `A2_delayed_reward_only` | +10 | 0 | 0 | 0 | 0.1 | end | ours |
| `B1_immediate_reward_punish` | +10 | -5 | -1 | 0 | 0.1 | 0 | ours (Taxi and Sutton & Barto ratios) |
| `B2_delayed_reward_punish` | +10 | -5 | -1 | 0 | 0.1 | end | ours |
| `B1_trap10` | +10 | -10 | -1 | 0 | 0.1 | 0 | ours, trap = -goal |
| `sparse_dyna` | +10 | 0 | 0 | 0 | 0 | 0 | Sutton & Barto Dyna Maze, FrozenLake |
| `kenton` | +10 | -10 | 0 | 0 | 0 | 0 | Kenton et al. 2019 |
| `russell_norvig` | +10 | -10 | 0 | -0.4 | 0 | 0 | Russell & Norvig 4x3 world |
| `russell_norvig_matched` | +10 | -10 | 0 | size-matched | 0 | 0 | Russell & Norvig, step cost scaled to maze size |
| `ai_safety` | +10 | -10 | 0 | -0.2 | 0 | 0 | AI Safety Gridworlds lava world |
| `ai_safety_matched` | +10 | -10 | 0 | size-matched | 0 | 0 | AI Safety lava world, step cost scaled to maze size |
| `minigrid` | time-dependent | 0 | 0 | 0 | 0 | 0 | MiniGrid |

"Size-matched" scales the published step cost so the shortest path costs the same share of the goal
as in the original maze (Russell & Norvig: 5 steps; AI Safety lava world: 8 steps).

## Agent and metrics

Fixed for every scheme (`DEFAULTS` in `qlearning.py`): 500 episodes, learning rate 0.2, discount 0.95,
epsilon-greedy from 1.0 to 0.05 over the first 70% of episodes, time limit 10 x shortest path.
Every 10 episodes the greedy policy is tested 20 times.

| Metric | Meaning |
| --- | --- |
| `episodes_to_90`, `steps_to_90` | training episodes / environment steps until the **moving average of the last 3 tests** (30 episodes) reaches 90% success (`stable_window` in `DEFAULTS`; 1 = first single test, which is noisy) |
| `final_success` | test success after training |
| `trap_falls`, `wall_bumps` | counted during training |
| `punishment_share` | share of all feedback received that was negative (planned MAP-Elites axis) |
| `mean_feedback_delay` | average steps between an event and its reward (planned MAP-Elites axis) |

Outputs in `results/`: `summary.csv`, `runs.csv`, `overview.png` (median episodes to 90% for every
maze and scheme), `curves_<maze>.png`, `mazes.png`.
Why a moving average: during training the greedy policy oscillates, so a single lucky test could
reach 90% long before the agent has really learned (e.g. B1 on `dyna_9x6_2traps`, seed 1: 95% at
episode 80, then 45% for the next 140 episodes). Since this metric is the fitness of the
evolution, the noisy version would reward luck.


## Evolving reward schemes

**Genome.** Five genes, each searched in a normalised [0, 1] range and decoded by `evolve.decode()`:

| Gene | Range |
| --- | --- |
| `trap` | -20 ... 0 |
| `wall` | -5 ... 0 |
| `step` | -1 ... 0 |
| `progress` | 0 ... 1 |
| `delay` | 0 ... 30 steps (integer; 0 = immediate) |

The goal reward is fixed at +10: for tabular Q-learning from all-zero Q-values only the ratios
between rewards matter, so a free goal gene would be redundant.

**Fitness** (minimised): mean `episodes_to_90` over 5 training seeds (0-4, the same for every
genome), with a penalty of 1000 (= 2 x 500 episodes) for each seed that never reaches 90%.

**MAP-Elites** (Mouret & Clune 2015): 10x10 archive over punishment share x mean feedback delay,
both measured during training. 100 random genomes, then batches of 50 Gaussian mutations
(sigma = 0.1) of random elites.

**Differential Evolution** (Storn & Price 1997): DE/rand/1/bin, population 20, F = 0.5, CR = 0.9.

**Random search** (the non-evolutionary baseline; Bergstra & Bengio 2012): 5000 genomes drawn
uniformly at random, no selection and no variation. Every evaluation goes into a map with the same
cells and the same rule as MAP-Elites (keep the better scheme per cell), so random search is
"MAP-Elites without evolution". With the same run seed, its first 100 genomes are exactly
MAP-Elites' initial random genomes; afterwards MAP-Elites mutates its elites while random search
keeps drawing new genomes.

**Fair comparison.** Same genome, same bounds, same fitness and the same budget of 5000 fitness
evaluations for all three algorithms; 30 independent runs each (10 in the first full experiment).

**Re-evaluation.** Picking the best of thousands of noisy 5-seed scores also picks lucky ones, so
the winner of every run and every baseline is retrained from scratch on 30 fresh seeds
(1000-1029) on:

| Maze | Role |
| --- | --- |
| `dyna_9x6_3traps` | training maze: sample efficiency |
| `dyna_18x12_3traps`, `dyna_27x18_3traps` | same layout, 2x and 3x bigger: effect of size only |
| `dyna_9x6_2traps` | same layout, different traps |
| `maze_8x8`, `maze_10x10`, `lava_7x5` | unseen layouts: generalisation |
| `unseen_6x8`, `unseen_7x7`, `unseen_9x7`, `unseen_11x8`, `unseen_12x10` | unseen random layouts (never used for training, also not by `multimaze/`) |

The `valid_*` mazes are not in this list on purpose: they are only for choosing configurations in
`screening/`, so no result is reported on the mazes a configuration was chosen with.

`analyze.py` reports the six main baselines (A1, A2, B1, B2, `sparse_dyna`,
`russell_norvig_matched`); `python analyze.py --all` includes every baseline and maze.

**Statistics.** The algorithms are compared pairwise (MAP-Elites vs DE, and each vs random search)
with one value per run (the winner's mean N90 over the fresh seeds). Against the baselines, every
winner is tested on its own
(30 vs 30 fresh seeds): the winners of different runs are different reward schemes, so pooling
them would overstate the sample size. `stats_summary.csv` counts how many winners are
significantly faster or slower than each baseline; `stats.csv` holds every test. The p-values are
Holm-corrected within two families, because they answer two different questions: the algorithm
comparisons (one value per run, 3 pairs x 12 mazes) and the scheme-vs-baseline tests (one test per
winner, baseline and maze); each family is corrected over all mazes together.

**Quality-diversity.** `qd.csv` compares what each algorithm returns on the 10x10 grid: the
MAP-Elites archive, the random-search map and DE's final population. It reports cells filled, cells whose elite
learned on all 5 evaluation seeds, and the QD-score (sum over filled cells of 1000 - fitness).

## Saved results

`results/` is ignored by git, except for dated snapshots of complete experiments:

| Folder | Contents |
| --- | --- |
| `results/2026-11-15_laptop/` | 10 MAP-Elites + 10 DE runs (budget 5000), re-evaluation on 30 fresh seeds, analysis |
| `results/2026-11-26_scaling/` | The same runs + 10 random-search runs, re-evaluation and analysis, transfer test (1x to 4x), trap-vs-goal rule, scaling analysis, archive test, no-progress control |
| `results/2026-11-29_e2_retest/` | E2: the transfer-test failures at 3x and 4x retrained with twice the episodes (`scaling/retest.py`) |
| `results/2026-11-30_e5_discount/` | E5: the winners with progress 0.1 and stronger step penalties at gamma 0.90, 0.95 and 0.99 (`scaling/discount.py`) |
| `results/2026-12-01_hpc/` | Full experiment on the UniTN HPC cluster: 10 MAP-Elites + 10 DE + 10 random-search runs (budget 5000), re-evaluation on 30 fresh seeds on 13 mazes, analysis |
| `results/2026-12-03_hpc30/` | **Final results.** 30 runs per algorithm (runs 0-9 = `2026-12-01_hpc`), re-evaluation and analysis, transfer test (1x to 4x), trap-vs-goal rule, scaling analysis, archive test, E2 and E5; see its `README.md` |
| `results/2026-12-07_multimaze/` | Multi-maze set A (layouts): 10 runs per algorithm (runs 0-9), re-evaluation on 30 fresh seeds on 13 mazes, analysis. Superseded by `2026-12-13_multimaze` (these are its runs 0-9 of set A) |
| `results/2026-12-13_multimaze/` | **Multi-maze experiment.** Sets A (layouts), S (sizes) and B (both), 30 runs per algorithm each, re-evaluation, transfer test, rule and archive test per set, comparison with the single-maze runs; see its `README.md` and `multimaze/README.md` |
| `results/2026-12-13_budget1000/` | Budget test: 30 runs per algorithm with 1000 evaluations on the single maze and on set A, re-evaluation, comparison; see `budget/README.md` |
| `results/2026-12-13_tuned_b1/` | Tuned B1: grid search of B1's progress weight and step cost on every training set, tests like the winners, comparison; see its `README.md` |

To redo the analysis of a snapshot: `python analyze.py --dir results/2026-11-15_laptop`.
To save a new experiment, move `results/evolution`, `results/reevaluation.csv` and
`results/analysis` into a new dated folder and add it to `.gitignore` like the existing one.


## Results of the full experiment (HPC, 30 runs per algorithm, 1-3 Dec 2026)

Setup: 30 runs per algorithm (MAP-Elites, DE, random search), budget 5000 evaluations, training
maze `dyna_9x6_3traps`. The best scheme of every run and the baselines were retrained on 30 fresh
seeds on the training maze and 12 other mazes. Everything ran with Python 3.11 on the cluster.
Files: `results/2026-12-03_hpc30/` (its `README.md` lists them). The 10-run version of points 1-4
is the snapshot `results/2026-12-01_hpc`; with 30 runs the numbers barely change.

N90 = episodes needed to reach 90% success (lower is better; 1000 = never learned within 500
episodes). "Faster in k/30" = number of the 30 evolved schemes (one per run) that learn
significantly faster than the baseline (Mann-Whitney U, Holm correction within the
scheme-vs-baseline tests), from `analysis/stats_summary.csv`.

**1. Sample efficiency on the training maze (`dyna_9x6_3traps`).** The answer to the main
question is yes. All three searches find schemes that learn about 1.6x faster than the best
hand-made scheme, and every winner learns on all 30 fresh seeds:

| Candidate | Median N90 [IQR] | Learned |
| --- | --- | --- |
| DE best / ME best / RS best | 110 [100-130] / 120 [100-150] / 120 [100-140] | 100% |
| B1 immediate reward + punishment (best baseline) | 190 [152-228] | 100% |
| Russell & Norvig (matched) | 230 | 100% |
| A1 immediate reward only | 275 | 63% |
| sparse Dyna, B2, A2 (delayed or sparse) | 1000 | 0-10% |

Against B1, DE is faster in 30/30 runs, random search in 26/30, MAP-Elites in 25/30 (the other
runs: no significant difference). Against every other baseline all 90 evolved schemes are faster.

**2. MAP-Elites vs DE vs random search: about equal for finding one scheme.** During evolution
DE reaches the best training fitness (median of the 30 runs, mean N90 over the 5 evaluation
seeds): 88 for DE, 100 for MAP-Elites, 104 for random search (all three pairs significant), and DE
converges within about 500 evaluations (`convergence.png`). On fresh seeds the gap shrinks to 110 /
120 / 120: most of it was fitting the 5 evaluation seeds (winner's curse). None of the 36
algorithm-vs-algorithm comparisons (3 pairs x 12 mazes, one value per run) is significant after
Holm correction (smallest corrected p = 0.09, DE faster than MAP-Elites on `unseen_7x7`). DE's
winners have equal or slightly lower medians on most mazes (A12 of MAP-Elites vs DE below 0.5 on
10 of 12 mazes), a small and consistent but not established difference. (Note of 25 Dec: on the training
maze alone DE vs MAP-Elites has p = 0.008 uncorrected; it is significant when corrected for the three
pairs, not when corrected for all 36 comparisons.)

**3. Generalisation to mazes never seen during evolution.**
- *Same layout, bigger (18x12, 27x18) or fewer traps (9x6, 2 traps):* the evolved schemes stay at
  the top with B1 but are no longer significantly faster than B1 (0/30 runs for every algorithm);
  they are still faster than every other baseline. At 27x18 the medians are 160 vs 170.
- *Hand-made layouts:* `lava_7x5` median 80 vs 120 for B1, not significant against B1 (0/30);
  `maze_8x8` 90-100 vs 135 for A1 (faster than A1 in 11-18/30 runs); `maze_10x10` the simple A1 is
  as good as the evolved schemes (155 vs 150-160; no difference, except one MAP-Elites winner slower).
- *Unseen random layouts:* small ones (6x8, 7x7): evolved schemes faster than B1 in 26-29/30
  runs. Larger ones (9x7, 11x8, 12x10): medians 350-360 / 315-355 / 270-300 vs 460 / 430 / 370 for
  B1, learned 72-85%; on 12x10, where B1 learns on every seed, 4-8 of the 30 winners of each
  algorithm are slower than B1.

**4. Quality-diversity (`analysis/qd.csv`, mean of 30 runs).** MAP-Elites fills 63.0 cells of the
map (58-65; 54.4 with schemes that learn), QD-score 40,826; random search, placed in the same
grid, fills 47.4 cells (35.8 learning, QD-score 27,590); DE converges to a single niche (1.2
cells). MAP-Elites vs random search: p < 1e-10 for cells and QD-score.

**5. Bigger copies of the training maze (transfer test, 1x to 4x, 2,741 schemes: the 90 winners,
the learning elites of every map, the hand-made schemes; 10 seeds, 500 x size episodes).** All 90
winners still learn up to 4x, but their advantage over B1 is gone (corrected 25 Dec: on 20 seeds they
need about 15% more episodes than B1 at 4x). Of the archive elites, 94% / 83% / 57% / 32% of MAP-Elites' and 97% / 90% / 71% / 48% of
random search's learn at 1x / 2x / 3x / 4x (`scaling/transfer/analysis/fig_size_curve.png`).

**6. The trap-vs-goal rule (computed from the rewards alone, no training).** Where it says a trap
(or the time limit) is the best ending, the scheme fails in 96% of the cases (333 of 348
scheme-size pairs), but this explains only 11% of all failures (15% at 4x): most failures are
"too slow". Two interventions support it (corrected 25 Dec: only for delays under 20 steps, not as a
general necessary condition; E5 is the weaker one):
- *E2, twice the episodes:* 69% of the "too slow" failures now learn, against 15% of the "trap is
  better" ones; with delays under 20 steps 73% vs 1% (1 of 173). With delays of 20 or more the
  rule is weaker (34% of its failures learn), as expected for a tabular learner.
- *E5, discount factor 0.90 / 0.95 / 0.99 (90 winners with stronger step penalties, 2x and 3x):*
  no variant learned where the rule says trap (0 of 1,123 cells); where the prediction flips to
  trap at a higher gamma, every variant that was learning stops (56 of 56 and 88 of 88), against
  30% and 45% of the variants whose prediction stays "goal" (Fisher p < 1e-26; corrected 25 Dec:
  about 50% and 66% when step cost and maze size are equal).

What makes a scheme survive bigger mazes (run-aware test, `scaling/transfer/analysis/genes.csv`
and `logistic.csv`): a larger margin of the goal over the other endings and shorter delays at every
size; at 3x and 4x more progress shaping and a smaller step cost, while at 2x a stronger step cost
and trap penalty still help. Step costs add up with path length, which is the rule's mechanism.

**7. Picking from the map (archive test; see the correction in "Current direction").** From every map, one scheme is picked by a short check
on the 2x maze and tested with 20 fresh seeds on 3x and 4x, against the run's winner:

| Median episodes (run means) | 3x | 4x |
| --- | --- | --- |
| MAP-Elites: pick / winner | 217 / 244 | 284 / 307 |
| Random search: pick / winner | 217 / 243 | 285 / 326 |
| DE: pick / winner | 240 / 244 | 314 / 328 |
| B1 | 254 | 282 |

The pick beats the winner for MAP-Elites (paired, corrected p = 1e-4 at both sizes) and random
search (p < 1e-5), and the MAP-Elites pick beats DE's winner and DE's pick (p < 1e-4). DE gains
little (only at 4x, p = 0.047) because its population collapses to one niche. The MAP-Elites and
random-search picks are equal (A12 0.55 and 0.51), and no pick differs significantly from B1.

**In short.** Evolved rewards learn clearly faster than hand-made and published ones on the
training maze and stay among the best on unseen mazes, but their advantage over the best hand-made
scheme disappears on bigger copies of the same maze. A rule computed from the rewards alone
predicts which schemes cannot learn a bigger maze (for delays under 20 steps), supported by changing
the training budget (E2) and the discount factor (E5). The three search methods are about equal at
finding one scheme; what helps on bigger mazes is testing a few good archived schemes again (corrected 25 Dec: not diversity),
and here random search's archive works as well as MAP-Elites'.

## Results of the multi-maze experiment, the budget test and tuned B1 (5-13 Dec 2026)

Details, tables and the plans written before the runs: `multimaze/README.md` and `budget/README.md`.

1. **Training variety buys transfer along its own dimension.** Rewards evolved on six layouts learn
   unseen layouts faster than the single-maze winners (A12 0.63, Holm p = 0.02), with no cost on
   the training maze and no gain on bigger mazes. Rewards evolved on the maze at two sizes are
   faster on the 4x copy (A12 0.62, p = 0.03) but not significantly at 3x, so by the rule fixed in
   advance there is no evidence that size variety helps on bigger mazes. Mixing both keeps the
   layout gain but not the size gain (compared with the single-maze winners).
2. **The step cost depends on the training mazes:** stronger after training on small layouts
   (-0.69), weaker after training on two sizes (-0.50), in between with both (-0.59; single maze
   -0.61). The weaker step cost with two sizes is what the rule suggests; the stronger one with layouts is
   not explained by path length (corrected 25 Dec: the six mazes have the same mean path, 16 steps).
3. **A clean check on the 2x copy beats evolving with it** (corrected 25 Dec, see "Current direction":
   an effect of the extra test seeds, not of the archive's diversity): a scheme picked from a single-maze map
   (MAP-Elites or random search) after a check on the 2x copy is faster at 3x and 4x than the
   winners evolved with the 2x copy in the fitness (217 vs 241 and 284 vs 310 episodes,
   p < 10^-9). DE cannot do this: its population collapses.
4. **A smaller budget does not favour MAP-Elites:** with 1000 evaluations its winners are not
   faster than random search's on fresh seeds, and on the single maze slower (A12 0.32); DE's are
   the fastest. Mutating around good scores also fits the luck of the five training seeds.
5. **A tuned hand-made scheme is as good as evolution on the training maze:** B1 with progress 0.8
   and step -0.5, found by a grid of 121 combinations on the same seeds, needs 115 episodes on
   fresh seeds (winners 119, B1 186). Evolution's contribution is finding this recipe without
   knowing which parameters matter.

## First findings

- The 9x6 Dyna Maze with 2-3 traps gives the widest spread between reward schemes; without traps
  every scheme learns quickly, while in the 8x8 and 10x10 several schemes never learn.
- Delayed rewards fail once traps end the episode: progress collected before falling into a trap is
  paid out at the trap step, so falling into a trap after making progress looks rewarding.
- The progress reward uses shaping gamma = 1. With the agent's gamma (0.95) in the potential-based
  formula, standing still far from the goal earned a small reward every step and the agent learned
  to sit still.
- The first test above 90% is a noisy measure of learning: the greedy policy oscillates, so we
  use the moving average of the last 3 tests (see Agent and metrics).

## Plan of 23 Nov 2026 (implemented)

Direction agreed after the TA's feedback ("something extra is missing"; bigger mazes are much
harder). Kept as the record of the plan: the steps are now implemented (checklist below), and the
numbers in this section come from the quick pilot checks made before; the results are in the
snapshots and in `scaling/README.md`.

### 1. How far does a reward scheme from the small maze scale?

- Train the evolved schemes (the winners and the whole MAP-Elites archive) on bigger copies of
  the training maze (`dyna_18x12_3traps`, `dyna_27x18_3traps` from the `scaled-mazes` branch,
  maybe a 5x copy) and find the size at which each scheme stops working.
- Which genes decide it, and which kinds of schemes (map cells) stay useful: a "transfer map",
  i.e. the MAP-Elites map coloured by performance on the bigger maze.
- A rule from the RL lecture (Russell & Norvig 4x3 world, optimal policy vs step reward): if
  walking to the goal pays less than walking into the nearest trap, the agent learns to end the
  episode in a trap. Step costs add up over a longer path, so this can flip when the maze grows;
  a progress reward can make up for it. The rule gives a predicted size limit for every scheme,
  to compare with the observed one.
- Optional reference: evolve directly on one big maze (server) and compare small-maze winners
  with big-maze winners on the big maze.
- Random search with the same budget as the non-evolutionary baseline.

Pilot (MAP-Elites run 7 archive and all 20 winners, 3 seeds, 1500 episodes on the 3x maze): all 20
winners still learn the 3x maze, but only 29 of the 54 learning elites do. The failures are mostly
long-delay and almost-only-punishment schemes. For 12 elites the trap pays more than the goal on
the 3x maze, and all 12 fail. On the 3x maze the hand-made B1 is as fast as the transferred
winners (180 vs 205-215 episodes), while most other hand-made schemes fail or slow down a lot.

### 2. Drift (slip) as a second condition

Our agent: with probability 0.1 the move is replaced by a random one of the 4 directions
(92.5% intended, 2.5% each side, 2.5% back). The RL lecture's 4x3 world uses 80% intended and
10% to each side.

- Test condition: re-test the schemes at higher drift; together with size this gives a
  "size x drift" limit for every scheme.
- Training drift as a gene (always tested at the normal drift). With learning speed as the only
  fitness, evolution would simply pick no drift, so this needs a second objective: safety (final
  success, trap falls). Multi-objective evolution (NSGA-II, lab 2) or a map axis.

Pilot (20 seeds on the small maze, 6 on the 3x maze, always tested at drift 0.1): more drift in
training means slower learning (DE winner on the small maze: 100 / 120 / 150 / 195 episodes at
drift 0 / 0.1 / 0.2 / 0.3) but slightly safer final policies (final success about 0.90 at drift 0
vs 0.94 at 0.2; B1 on the 3x maze 0.92 vs 0.99). Drift only in the first 30% of training
("early 0.3") was not faster. Drift interacts with the scheme: on the small maze B1 slows down
much more with drift than the evolved winners (100 -> 205 vs 100 -> 100-120 episodes).

### Implementation steps

- [x] 1. Random search as a third algorithm: `evolve.random_search`, `run_evolution.py --algo random`,
  label "RS best" in `reevaluate.py` and `analyze.py`. Same budget and output format as DE.
- [x] 2. Multi-maze evolution (`multimaze/`, see its README): the fitness of a scheme is its average
  over a fixed, seeded set of small random training mazes of different sizes (about 6x6 to 12x8,
  with traps), 1 seed per maze, so one evaluation costs about the same as now. Each maze's result
  is divided by that maze's episode budget before averaging. The test mazes (the hand-made ones
  and the scaled copies) are never used for training. The existing runs become the
  "single-maze" condition. Question: do schemes evolved on several small mazes learn bigger and
  unseen mazes faster than single-maze schemes and hand-made ones?
- [x] 3. `scaling/transfer.py` (see `scaling/README.md`): train new agents with the saved reward schemes (the winners of every
  run, every MAP-Elites elite, and the hand-made baselines; from single-maze, multi-maze and
  random-search runs) on bigger copies of the training maze, with new seeds. One CSV with
  episodes to learn, learned or not, final success and trap falls. Adds a 4x (and maybe 5x) copy
  to `gridmaze.SCALED` (added: 4x and 5x).
- [x] Screening (`screening/`, see its README): every configuration (training set, `--combine`,
  gene ranges) gets 3 short runs (budget 2000) for MAP-Elites and DE; the winners are compared on
  five separate validation mazes (`valid_*`), so the test mazes stay untouched. Full runs only for
  the one or two best. Needed for it: `--combine mean|relative|worst` and `--variant` in
  `multimaze/run_multimaze.py`.
- [x] 4. `scaling/rule.py` (see `scaling/README.md`): for every scheme and maze size, the best
  ending (goal, trap or time limit) of the best path in the maze without slip, computed exactly
  with the same rewards, delays, discount and time limit as the agent; the margin of the goal, and
  the predicted size limit. Compared with the observed size limit from step 3. Two other ways to
  compute it (the lecture's simple comparison, and the same with slip) are described there.
- [x] 5. Figures: a transfer map (the MAP-Elites map coloured by each scheme's size limit, observed
  and predicted by the rule) and a size curve (episodes to learn vs maze size, evolved winners vs
  hand-made baselines): `fig_transfer_map` and `fig_size_curve` from `scaling/analyze_scaling.py`.
- [x] E2. Double-budget retest of the transfer-test failures (`scaling/retest.py`, see
  `scaling/README.md`, results in `results/2026-11-29_e2_retest/`): 68% of the "too slow"
  failures learn with twice the episodes, only 16% of the "trap is better" ones; the rule holds as
  a necessary condition for feedback delays under 20 steps.
- [x] E5. The discount factor (`scaling/discount.py`, see `scaling/README.md`, results in
  `results/2026-11-30_e5_discount/`): no variant learned where the rule says a trap is best (0 of
  363 cells); when gamma flips the prediction to "trap", every variant that had learned stops
  (45 of 45), against 29 to 39% of the variants whose prediction stays "goal".
- [x] 6. Drift as a test condition (see `scaling/README.md`): a drift style in `gridmaze.py`
  ("uniform", ours and the default; "sideways", the lecture's 80% / 10% / 10%), separate training
  and test drift in `qlearning.train()` (`train_slip`), `--drift` and `--train-slip` in
  `transfer.py`, and `Maze.best_success()` (the best possible success at a drift, to tell a failed
  scheme from an impossible maze).

Optional:

- Intelligent trial and error (Cully et al. 2015) on the big maze: use the MAP-Elites map's
  small-maze scores as a first guess, train with the most promising scheme, update the guesses
  for the neighbouring cells, and stop when one is good enough. A few trainings instead of a new
  evolution. In the pilot, the best elite of the map needed 200 episodes on the 3x maze, the
  small-maze winner 290 and the hand-made B1 180.

Later:

- Multi-maze evolution with a 2x maze in the training set: now part of the multi-maze experiment
  (sets S and B, see `multimaze/README.md`).
- Evolve the training drift together with the reward scheme (two objectives: speed and safety,
  e.g. NSGA-II), as a variant.
- Evolve directly on one big maze as a reference for the transferred schemes. Needs `--episodes` in
  `run_evolution.py` and a "never learned" penalty of 2 x episodes in `evolve.py`; server.

### Open decisions

- Multi-maze training set: chosen for now (see `multimaze/README.md`): the training maze plus five
  random mazes from 6x6 to 12x8 with 2 to 6 traps, one run each, plain mean of N90. Screening
  compares it with 2 runs per maze (`A2`), the `relative` and `worst` combinations, and a wider
  progress range. Decided on 5 Dec 2026 for the multi-maze experiment: sets A, S and B with the
  plain mean, 30 runs per algorithm (`multimaze/README.md`).
- Screening protocol: chosen for now (see `screening/README.md`, with alternatives and how to
  switch): 3 runs per algorithm, budget 2000, MAP-Elites and DE, winners re-evaluated on the 5
  validation mazes with 10 seeds, scored by the mean episodes to 90%, `single` as the reference.
- Transfer test (step 3): chosen for now (see `scaling/README.md`, with alternatives and how to
  switch): sizes 1x to 4x (5x available), 500 x size training episodes, "learns a size" = at
  least 80% of 10 seeds, size limit = biggest size learned with every smaller size learned too,
  all runs' winners plus the learning elites. To review after the first full run.
- Trap-vs-goal rule (step 4): chosen for now: the exact best path in the maze without slip
  (method 2 in `scaling/README.md`). To review with the full transfer run: if many failures with
  "goal best" remain, add method 3 (with slip).
- Drift (step 6): chosen for now: ours (uniform 0.1) stays the default everywhere; the transfer test
  adds uniform 0.2 and 0.3 and the lecture's sideways 0.2, learned and tested at the same drift.
  To review after the first run: the levels, and whether "learns" should be relative to the best
  possible success (see `scaling/README.md`).
- Whether evolving the training drift (two objectives) is in scope.

### Related work (for the report)

The PDFs are in the shared `papers-for-project` folder.

- Singh, Lewis, Barto & Sorg (2010), Intrinsically Motivated RL: An Evolutionary Perspective:
  rewards as designed by evolution; the best reward depends on the environments an agent faces.
- Niekum (2010), Evolved Intrinsic Reward Functions for RL: rewards evolved with genetic
  programming beat Singh et al.'s brute-force search; fitness over a set of environments.
- Kanagawa & Doya (2024), Evolution of Rewards for Food and Motor Action by Simulating Birth and
  Death: evolved rewards change with environment size; in a small, easy environment the
  selection pressure is weak and the rewards hardly evolve.
- Zheng et al. (2020), What Can Learned Intrinsic Rewards Capture?: learned rewards transfer to
  other agents and to changed dynamics, transferred policies do not. Why we transfer the reward
  scheme and train a new agent.
- Chiang, Faust, Fiser & Francis (2019), Learning Navigation Behaviors End-to-End with AutoRL:
  evolutionary reward search in a small training map, policies used in buildings up to 30x
  bigger (they transfer the policy, we transfer the reward). Notes agents ending episodes early
  to exploit the reward.
- Cully, Clune, Tarapore & Mouret (2015), Robots that can adapt like animals: the MAP-Elites map
  as a first guess when conditions change (intelligent trial and error).
- Usaratniwart, Gao, Ong & Akimoto (2026), Evolutionary Bilevel Reward Shaping for Generalization
  in RL (GERS): CMA-ES tunes reward weights using scores on other environments than the training
  one; plain PPO overfits its training environment.
- Taylor & Stone (JMLR 2007 or their 2009 survey): transfer between smaller and bigger versions of
  a task; time to reach a threshold and total time (source + target) as transfer measures.
- One line each: Oh et al. (2020), Discovering RL Algorithms (an update rule found on toy grid
  worlds works on Atari); Goyal et al. (2019), InfoBot (random exploration reaches the goal less
  and less often as environments grow); Bewley et al. (2022), Reward Learning with Trees
  (negative rewards on every step push agents to end episodes; next to the Russell & Norvig
  slide for the trap rule).

### Ideas for later

- Co-evolution of worlds and reward schemes (Lecture 11, POET): mazes (traps, drift, size) evolve
  to be hard for the current reward schemes, and the schemes evolve to cope with them.
- Compression of big mazes (fixed blocks or a quadtree, with a danger margin around traps):
  evolve or plan on the small version and use it on the big one. Prototype: guiding the progress
  reward with the distance on a compressed map works on 30x30 and 50x50 mazes (slower than with
  the true distance, while without any guidance the agent never learns).


## Report planning

The plan of 13 Dec 2026 (three questions, list of cuts) is replaced by the two-question report, see
"Current direction". The old plan is in the archive branch.

### Future work

Random search is as good as MAP-Elites here because the space is small (five genes), good rewards
are everywhere (a wide plateau), and the five-seed fitness is noisier than the differences between
good rewards. A wider search should favour MAP-Elites; the multi-maze runs already point that way
(its training lead over random search grew from 100 vs 104 on the single maze to 122 vs 134 on
Layouts).

1. **Richer reward genome:** state-dependent rewards, e.g. weights for the distance to the nearest
   trap, the distance to the goal, revisiting a cell and standing next to a wall; in the extreme
   one reward value per cell (54 genes for the 9x6 maze); also the curiosity bonus of the first
   design. With dozens of genes most random combinations are bad, while MAP-Elites mutates rewards
   that are known to work.
2. **Deceptive mazes:** mazes where following the progress signal leads into a dead end, the
   classic test for novelty search and quality diversity (Lehman & Stanley, 2011). Progress shaping
   itself becomes the trap and good rewards are rare; the trap-vs-goal rule could predict which
   rewards fail.
3. **More behaviour dimensions:** a third descriptor (how much the agent explores, how often it
   falls into traps), so that many niches are rarely hit by random sampling.
4. **Less noise:** more training seeds per evaluation (or a fitness computed exactly where
   possible), so that a better optimiser's lead survives fresh seeds; the winner's curse is why
   DE's training lead disappeared.
5. **The archive as a repertoire** (Cully et al., 2015): with five genes a map holds only about five
   competitive schemes, all with delay 0, so there is little to choose from. Worth testing with a
   richer genome, map axes that describe what changes, and a change that really breaks the winner.
6. Co-evolution of mazes and rewards (POET) and maze compression: see "Ideas for later" above.

## References

- Mouret & Clune (2015), Illuminating search spaces by mapping elites (MAP-Elites)
- Lehman & Stanley (2011), Abandoning objectives: evolution through the search for novelty alone (novelty search, deceptive mazes)
- Auerbach, Iacca & Floreano (2016), Gaining Insight into Quality Diversity
- Singh, Lewis & Barto (2009), Where Do Rewards Come From?
- Niekum, Barto & Spector (2010), Genetic Programming for Reward Function Search
- Sutton & Barto (2018), Reinforcement Learning: An Introduction (Dyna Maze, Example 8.1)
- Leike et al. (2017), AI Safety Gridworlds
- Ng, Harada & Russell (1999), Policy Invariance Under Reward Transformations
- Arjona-Medina et al. (2019), RUDDER: Return Decomposition for Delayed Rewards
- Storn & Price (1997), Differential Evolution: A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces
- Mann & Whitney (1947), On a Test of Whether One of Two Random Variables is Stochastically Larger than the Other
- Holm (1979), A Simple Sequentially Rejective Multiple Test Procedure
- Vargha & Delaney (2000), A Critique and Improvement of the CL Common Language Effect Size Statistics of McGraw and Wong