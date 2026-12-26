# Evolving the rewards of a learning agent

Course project, Bio-Inspired Artificial Intelligence, University of Trento, December 2026.
Martin Krisak and Giorgia Mazzarello.

An evolutionary algorithm designs the **rewards** of a Q-learning agent that has to cross a slippery maze with traps.
We ask:

1. Does evolution find better reward schemes than hand-made ones, and does the search algorithm matter?
2. Do these schemes keep their advantage when the maze grows, and if not, why?

## The idea in four steps

1. A **reward scheme** is five numbers: trap penalty, wall penalty, cost per step, progress weight, delay. The goal always pays +10.
2. Its **fitness** is N90: the training episodes a Q-learning agent needs until it reaches the goal in 90% of the tests
   (mean over 5 seeds, lower is better, 1000 = never).
3. **MAP-Elites, Differential Evolution and random search** look for good schemes: 5000 evaluations per run, 30 runs each.
4. The best scheme of every run (its *winner*) is **trained again on new seeds**, because the best of 5000 noisy scores is partly lucky.

## Files

| File | What it does |
| --- | --- |
| `gridmaze.py` | the mazes, and how a maze is enlarged |
| `rewards.py` | what a reward scheme is; the two hand-made schemes |
| `qlearning.py` | trains one agent and measures N90 |
| `evolve.py` | fitness, MAP-Elites, Differential Evolution, random search |
| `run_evolution.py` | one evolution run, saved as one JSON file |
| `common.py` | shared by the scripts below: load the winners, run jobs in parallel, Holm correction |
| `tune_handmade.py` | the grid of 121 combinations for the tuned hand-made scheme |
| `rq1.py` | question 1: winners on new seeds, comparison of the algorithms |
| `rq2.py` | question 2: bigger mazes, and two repairs (step cost, trap penalty) |
| `trap_test_plan.md` | the test of the trap penalty: the plan, written before it was run, and the results |
| `figures.py` | the four figures of the report |
| `tests/`, `hpc/` | unit tests; scripts for the university cluster (PBS) |
| `results/` | all data used in the report |

## How to run

Python 3.11 (newer versions round an average of exactly 90% differently, which moves N90 in about 5% of the trainings); `pip install -r requirements.txt` (needed for the tests, the statistics and the figures).

```bash
python -m unittest tests/test_code.py                               # quick check of the code
python run_evolution.py --algo mapelites --run 0 --budget 200 --out results/new   # a short evolution run
python rq1.py report                                                # numbers of question 1 from the stored data
python rq2.py report                                                # numbers of question 2
python figures.py --out figures                                     # the figures
```

`python rq1.py run` and `python rq2.py run` make the data again in `results/new/` (a few minutes, and a few hours on a laptop). The
evolution runs were made on the university cluster (`hpc/`).

## Data

- `results/evolution_runs_30-59/`: the 90 runs of question 1. `rq1_retest.csv`: their winners and the hand-made schemes on 200 new seeds.
- `results/evolution_runs_00-29/`: 90 earlier runs. The winners of runs 0-9 were used in a pilot that suggested the step-cost rule;
  the winners of runs 10-29 test it (`rq2_step_cost.csv`). The rule and the four tests were written down before the test
  (commit 8bc237b, 25 December 2026). The same winners, and the same file, test the stronger trap penalty (commit 979f311, 26 December 2026).
- `tuning_grid.csv`, and the printed reports (`*_report.txt`).

## What is not here

We tried more than the report shows: other gene ranges, evolution on several mazes, a smaller budget, other discount factors, delays in bigger mazes,
a comparison with the best schemes we know (a planned test for question 1, also confirmed), published reward schemes, three more versions of the step-cost test, and a check whether dying in a trap pays more than reaching the goal. All of it, with plans and results, is in the
branch `variants`. This branch keeps only what the report uses.
