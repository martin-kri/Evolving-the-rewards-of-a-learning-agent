# Results of the two final tests (25 December 2026)

Plan, hypotheses and conclusions: `final_tests/README.md`. The plan was committed (8bc237b, 19:27)
before the first run (19:29). Run on the UniTN cluster with Python 3.11.5.

- `rq1/evolution/`: 90 new evolution runs (30-59, 5000 evaluations), with every new best scheme (`improvements`)
- `rq1/ceiling.csv`, `rq1/report.txt`: winners, B1, tuned B1 and the five best known schemes on seeds 30000-30199
- `rq2/step_rule.csv`, `rq2/report.txt`: 60 winners (runs 10-29) on six mazes at 1x-4x with changed step costs
- `rq2/trap_vs_goal.csv`: verdict of the trap-vs-goal rule for the same schemes, mazes and sizes (`ending`: best ending; made after the tests)
- `cluster_output/`: logs of the cluster jobs
