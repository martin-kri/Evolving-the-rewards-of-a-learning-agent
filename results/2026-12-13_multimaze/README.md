# Multi-maze experiment (5-13 Dec 2026)

Which training variety makes evolved rewards transfer: different layouts, different sizes, or
both? The plan (written before the runs) and the results are in `multimaze/README.md`. The
single-maze condition is `results/2026-12-03_hpc30`.

| Folder | Contents |
| --- | --- |
| `A/` | Set A ("Layouts"): `evolution/` with 90 runs (30 per algorithm; runs 0-9 by Giorgia on 7 Dec, identical to `results/2026-12-07_multimaze/A`, runs 10-29 on 10 Dec), `reevaluation.csv` (13 test mazes, 30 fresh seeds), `reevaluation_train.csv` (the five other training mazes of set A, for the budget test), `analysis/` |
| `S/` | Set S ("Sizes", 12-13 Dec): 90 runs, `reevaluation.csv`, `analysis/` |
| `B/` | Set B ("Both", 12-13 Dec): 90 runs, `reevaluation.csv`, `analysis/` |
| `scaling/transfer_mm_<set>/` | Transfer test 1x-4x (10 seeds from 6000, 500 x size episodes) of every winner, learning elite and main baseline, with `analysis/` |
| `scaling/rule_mm_<set>/` | Trap-vs-goal rule for every scheme and size |
| `scaling/archive_pick_mm_<set>/` | Picks on the 2x copy, and the picks, winners and baselines on 3x and 4x (seeds 8000-8019) |
| `comparison/` | `main.csv`, `secondary.csv` and the full output `comparison.txt` of `multimaze/compare_conditions.py` |

All runs: budget 5000, `--combine mean`, default gene ranges, Python 3.11.5 on the UniTN cluster.
Set A runs 10-29 and sets S and B with commit a80890d (`hpc/multimaze_array.pbs`); set A runs 0-9
with the code of commit 77388de, same settings (the fitness of their winners is reproduced exactly
by the later code).

Redo the comparison:

```
python multimaze/compare_conditions.py --dir results/2026-12-13_multimaze --out results/2026-12-13_multimaze/comparison
```
