# Budget test (13 Dec 2026)

MAP-Elites vs random search (and DE) with 1000 instead of 5000 evaluations. The plan (written
before the runs) and the results are in `budget/README.md`.

| Folder | Contents |
| --- | --- |
| `single/` | 90 runs with 1000 evaluations on the single maze (`run_evolution.py`), `reevaluation.csv` (13 test mazes, 30 fresh seeds), `analysis/` |
| `A/` | 90 runs with 1000 evaluations on set A, `reevaluation.csv`, `reevaluation_train.csv` (the five other training mazes of set A), `analysis/` |
| `comparison/` | `results.csv` and the full output `comparison.txt` of `budget/compare_budget.py` |

Every run repeats exactly the first 1000 evaluations of the 5000-evaluation run with the same
number (checked by `compare_budget.py`). Python 3.11.5 on the UniTN cluster
(`hpc/multimaze_array.pbs` with `BUDGET=1000`). The 5000-evaluation runs are in
`results/2026-12-03_hpc30` (single maze) and `results/2026-12-13_multimaze/A` (set A).

Redo the comparison:

```
python budget/compare_budget.py --single-1000 results/2026-12-13_budget1000/single --a-1000 results/2026-12-13_budget1000/A --a-5000 results/2026-12-13_multimaze/A --out results/2026-12-13_budget1000/comparison
```
