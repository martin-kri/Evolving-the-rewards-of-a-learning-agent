# Tuned B1 (13 Dec 2026)

B1 (goal +10, trap -5, wall -1, immediate feedback) with its progress weight and step cost chosen
by a grid search on every training set, then tested like an evolved winner (multi-maze plan,
secondary analysis 8; results in `multimaze/README.md`).

| File | Contents |
| --- | --- |
| `grid.csv` | Training fitness of the 121 grid points (progress 0 to 1 x step 0 to -1, steps of 0.1) on the sets single, A, S and B, with the fitness of the evolution |
| `picks.csv` | The best grid point per set (ties: the smallest change from B1) and B1's own fitness |
| `reevaluation.csv` | The picks on fresh seeds 1000-1029: the 13 test mazes and the five other training mazes of set A; B1 on the training maze as a check |
| `test.csv` | The picks on the 3x and 4x copies, seeds 8000-8019, 500 x size episodes |
| `report.txt` | Output of the comparison with the winners of every condition |
| `run.log` | Output of the run |

Run in the cloud workspace of the Claude session on 13 Dec 2026 with Python 3.11.18 and the code of
commit 19a3553 (`python multimaze/tuned_b1.py --sets single A S B`). Check: B1 re-tested on the
training maze gives exactly the numbers of the main experiment on all 30 seeds. On the cluster,
`qsub hpc/tuned_b1.pbs` produces the same files.

Redo the comparison:

```
python multimaze/tuned_b1.py --report --out results/2026-12-13_tuned_b1 --conditions-dir results/2026-12-13_multimaze
```
