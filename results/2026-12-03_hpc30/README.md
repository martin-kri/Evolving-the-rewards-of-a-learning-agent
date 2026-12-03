# Final results: 30 runs per algorithm (UniTN HPC, 1-3 Dec 2026)

30 MAP-Elites + 30 DE + 30 random-search runs (budget 5000, training maze `dyna_9x6_3traps`),
with every analysis of the project run on them. Runs 0-9 are the runs of `results/2026-12-01_hpc`
(commit 7bb585c); runs 10-29 and all analyses were made with commit 79901ef. Everything ran on the
cluster with Python 3.11.5, 32 cores for the analyses. Commands: README, "30 runs per algorithm".
Main results: README, "Results of the full experiment".

| Folder / file | Contents | Made with |
| --- | --- | --- |
| `evolution/` | One JSON per run: settings, gene ranges (runs 10-29), history, archive or population, winner | `run_evolution.py` (`hpc/evolve_array.pbs`) |
| `reevaluation.csv` | The 90 winners and the baselines retrained on 30 fresh seeds on 13 mazes (39,780 runs) | `reevaluate.py` (`hpc/reeval.pbs`) |
| `analysis/` | Summary, statistics (Holm within two families), quality-diversity, boxplots, convergence | `analyze.py --dir results/hpc30` |
| `scaling/transfer/` | Transfer test: 2,741 schemes (90 winners, the learning elites, 6 hand-made) x 1x-4x x 10 seeds (109,640 runs) | `scaling/transfer.py` |
| `scaling/transfer/analysis/` | Rule vs outcome, failure kinds, run-aware gene test, logistic regression, figures | `scaling/analyze_scaling.py` |
| `scaling/rule/` | The trap-vs-goal rule for every scheme and size (no training) | `scaling/rule.py` |
| `scaling/archive_pick/` | Archive test: a pick from every map (selected on 2x) vs the winner, 20 fresh seeds on 3x and 4x | `scaling/archive_pick.py` |
| `e2_retest/` | E2: the 2,625 failures at 3x and 4x retrained with twice the episodes; `analysis.txt` | `scaling/retest.py` |
| `e5_discount/` | E5: the 90 winners with progress 0.1 and step -0.5 to -1.0, at gamma 0.90 / 0.95 / 0.99, 2x and 3x (27,000 runs); `analysis.txt` | `scaling/discount.py` |

To redo the statistics without training (seconds), from the repository folder:
```
python analyze.py --dir results/2026-12-03_hpc30
python scaling/analyze_scaling.py --transfer results/2026-12-03_hpc30/scaling/transfer/transfer.csv --rule results/2026-12-03_hpc30/scaling/rule/rule.csv
python scaling/archive_pick.py --out results/2026-12-03_hpc30/scaling/archive_pick --stats-only
python scaling/retest.py --analyze --transfer results/2026-12-03_hpc30/scaling/transfer/transfer.csv --rule results/2026-12-03_hpc30/scaling/rule/rule.csv --out results/2026-12-03_hpc30/e2_retest
python scaling/discount.py --analyze --csv results/2026-12-03_hpc30/e5_discount/discount.csv
```
