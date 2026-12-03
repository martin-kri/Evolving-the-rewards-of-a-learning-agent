"""E5: does learning follow the trap-vs-goal rule when the discount factor changes?

The rule (rule.py) predicts, from the rewards alone, whether the goal or a trap is the best way
to end an episode. The discount factor gamma changes that answer without touching the rewards or
the maze: a higher gamma makes the distant goal worth more, but also lets step penalties add up
over more steps. Over all 915 evolved schemes the rule predicts a U shape: trap endings are
rarest near our gamma = 0.95 and rise on both sides.

The test: take the 30 winners (which do learn), give them a small progress reward (0.1) and a
stronger step penalty, so that the rule's answer depends on gamma and size. For every variant,
the rule's prediction is computed first and saved; then agents are trained at each gamma. If the
rule is right, no variant learns where it predicts a trap, and variants whose prediction changes
between two gammas change their learning with it.

Run from the repository folder (Python 3.12 or newer, like the other runs):
    python scaling/discount.py --dry-run           # count the runs, estimate the time
    python scaling/discount.py --predict-only      # only the rule's predictions (seconds)
    python scaling/discount.py                     # predictions + training (9,000 runs)
    python scaling/discount.py --resume            # continue after a stop (same options)
    python scaling/discount.py --analyze           # the tables (also while it runs)

Writes results/discount/predictions.csv, results/discount/discount.csv and run_info.json
(results/ is ignored by git). Another run set, e.g. the HPC runs:
    python scaling/discount.py --dirs results/2026-12-01_hpc --out results/discount_hpc Seeds 6000-6009, as in the transfer test; 500 x size episodes.
Pilot (3 seeds): where the rule said trap, 0 of 51 variants learned; where it said goal, 11 of 29.

Why these step penalties: with progress 0.1, steps of -0.3 and -0.4 almost never make a trap the
best ending, and the predictions change with gamma mostly between -0.5 and -1.0 (about 110 changes
over the three gamma pairs on 2x and 3x, against 38 for -0.3/-0.4/-0.6/-0.8). Sizes 2x and 3x,
because on 4x the variants do not learn at all (pilot), so a prediction could not be checked there.
"""
import argparse
import csv
import dataclasses
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rule  # noqa: E402
import transfer  # noqa: E402
from qlearning import train  # noqa: E402

SNAP = os.path.join(ROOT, "results", "2026-11-26_scaling")
OUT = os.path.join(ROOT, "results", "discount")
PRED_CSV = os.path.join(OUT, "predictions.csv")
RUNS_CSV = os.path.join(OUT, "discount.csv")
PRED_COLS = ["winner", "algo", "run", "trap", "wall", "step", "progress", "delay", "scale", "maze",
             "gamma", "best_ending", "margin", "ret_goal", "ret_trap", "ret_timeout", "len_goal"]
RUN_COLS = ["winner", "algo", "run", "trap", "wall", "step", "progress", "delay", "scale", "maze",
            "episodes", "gamma", "seed", "rule_ending", "rule_margin", "learned", "n90",
            "final_success", "trap_falls"]
SEC = {2: 0.2, 3: 0.4}          # seconds per run on one core (measured: 360 runs, 2x and 3x)


def variants(a):
    """(winner candidate, variant scheme) for every winner and step penalty."""
    winners = [c for c in transfer.load_candidates(a.dirs, "none", a.runs) if c["kind"] == "winner"]
    out = []
    for c in winners:
        for s in a.steps:
            v = dataclasses.replace(c["scheme"], step=s, progress=a.progress,
                                    name=f"{c['scheme'].name}|step{s:g}|progress{a.progress:g}")
            out.append((c, v))
    return out


def base(c, v, k):
    return dict(winner=c["scheme"].name, algo=c["algo"], run=c["run"], trap=v.trap, wall=v.wall,
                step=v.step, progress=v.progress, delay=v.delay, scale=k, maze=transfer.SCALED[k])


def predict(a, vs):
    rows = []
    for k in a.scales:
        maze = transfer._maze(transfer.SCALED[k])
        for g in a.gammas:
            for (c, v), r in zip(vs, rule.best_returns(maze, [v for _, v in vs], gamma=g)):
                ending, margin = rule.judge(r)
                rows.append(dict(base(c, v, k), gamma=g, best_ending=ending, margin=round(margin, 5),
                                 ret_goal=round(r["ret_goal"], 5), ret_trap=round(r["ret_trap"], 5),
                                 ret_timeout=round(r["ret_timeout"], 5), len_goal=r["len_goal"]))
    os.makedirs(OUT, exist_ok=True)
    with open(PRED_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"rule predictions: {len(rows)} (variant, size, gamma) -> {PRED_CSV}")
    for k in a.scales:
        print(f"  {k}x: goal is the best ending for " + ", ".join(
            f"{sum(r['best_ending'] == 'goal' for r in rows if r['scale'] == k and r['gamma'] == g)}"
            f"/{len(vs)} at gamma {g:g}" for g in a.gammas))
    return {(r["winner"], r["step"], r["scale"], r["gamma"]): r for r in rows}


def _job(j):
    meta, v, k, g, seed, ending, margin = j
    r = train(transfer._maze(transfer.SCALED[k]), v, seed, episodes=500 * k, gamma=g)
    n = r["episodes_to_90"]
    return dict(meta, episodes=500 * k, gamma=g, seed=seed, rule_ending=ending, rule_margin=margin,
                learned=n is not None, n90=n if n is not None else 2 * 500 * k,
                final_success=round(r["final_success"], 3), trap_falls=r["trap_falls"])


def run(a):
    vs = variants(a)
    seeds = list(range(transfer.SEEDS_START, transfer.SEEDS_START + a.seeds))
    n_all = len(vs) * len(a.scales) * len(a.gammas) * len(seeds)
    done = set()
    if a.resume and os.path.exists(RUNS_CSV):
        with open(RUNS_CSV, newline="") as f:
            keep = [r for r in csv.DictReader(f) if r.get("trap_falls") not in (None, "")]
        done = {(r["winner"], float(r["step"]), int(r["scale"]), float(r["gamma"]), int(r["seed"])) for r in keep}
    todo = n_all - sum(1 for c, v in vs for k in a.scales for g in a.gammas for s in seeds
                       if (c["scheme"].name, v.step, k, g, s) in done)
    workers = a.workers or os.cpu_count() or 1
    est = sum(SEC.get(k, 2.0) for _ in vs for k in a.scales for _ in a.gammas for _ in seeds) * todo / max(n_all, 1)
    print(f"{len(vs) // len(a.steps)} winners x {len(a.steps)} step penalties (progress {a.progress:g}) x sizes "
          f"{' '.join(f'{k}x' for k in a.scales)} x gammas {' '.join(f'{g:g}' for g in a.gammas)} x {a.seeds} seeds"
          f" = {n_all} runs; {todo} to do; rough time {est / workers / 3600:.1f} h with {workers} workers")
    if a.dry_run:
        return
    pred = predict(a, vs)
    if a.predict_only or not todo:
        return
    jobs = []
    for c, v in vs:
        for k in a.scales:
            for g in a.gammas:
                p = pred[(c["scheme"].name, v.step, k, g)]
                for s in seeds:
                    if (c["scheme"].name, v.step, k, g, s) not in done:
                        jobs.append((base(c, v, k), v, k, g, s, p["best_ending"], p["margin"]))
    with open(os.path.join(OUT, "run_info.json"), "w") as f:
        json.dump(dict(python=platform.python_version(), started=time.strftime("%Y-%m-%d %H:%M"),
                       args={k: v for k, v in vars(a).items()}), f, indent=1)
    if a.resume and os.path.exists(RUNS_CSV):        # keep only complete rows, then append
        with open(RUNS_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RUN_COLS)
            w.writeheader()
            w.writerows({c: r.get(c, "") for c in RUN_COLS} for r in keep)
    new_file = not (a.resume and os.path.exists(RUNS_CSV))
    t0 = time.time()
    with open(RUNS_CSV, "w" if new_file else "a", newline="") as f, Pool(a.workers) as pool:
        w = csv.DictWriter(f, fieldnames=RUN_COLS)
        if new_file:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            w.writerow(row)
            if i % 200 == 0 or i == len(jobs):
                f.flush()
                el = time.time() - t0
                print(f"  {i}/{len(jobs)}  {el / 60:.0f} min, about {el / i * (len(jobs) - i) / 60:.0f} min left", flush=True)
    print(f"saved {RUNS_CSV}")


def _sign_p(n_for, n_against):
    """two-sided sign test (binomial, p = 0.5)"""
    n = n_for + n_against
    if n == 0:
        return float("nan")
    try:
        from scipy.stats import binomtest
        return binomtest(n_for, n, 0.5).pvalue
    except ImportError:
        from math import comb
        tail = sum(comb(n, i) for i in range(min(n_for, n_against) + 1)) / 2 ** n
        return min(1.0, 2 * tail)


def analyze(a):
    path = a.csv or RUNS_CSV
    if not os.path.exists(path):
        raise SystemExit(f"{path} does not exist yet")
    runs = defaultdict(list)
    ending = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["winner"], float(r["step"]), int(r["scale"]), float(r["gamma"]))
            runs[key].append(r["learned"] == "True")
            ending[key] = r["rule_ending"]
    n_seeds = max(len(v) for v in runs.values())
    cells = {k: v for k, v in runs.items() if len(v) == n_seeds}
    learns = {k: sum(v) / len(v) >= a.threshold for k, v in cells.items()}
    scales = sorted({k[2] for k in cells})
    gammas = sorted({k[3] for k in cells})
    steps = sorted({k[1] for k in cells}, reverse=True)
    print(f"{len(cells)} (variant, size, gamma) cells with all {n_seeds} seeds"
          f" ({len(runs) - len(cells)} still incomplete).")
    print(f"'learns' = at least {a.threshold:.0%} of the seeds reach 90% success; the rule's prediction is "
          "'goal' or 'trap' (a trap or the time limit is the best ending).\n")

    print("1. Does learning follow the rule? (per gamma, all sizes)")
    print(f"{'gamma':>7s}  {'rule says goal: learn':>24s}  {'rule says trap: learn':>24s}  {'Fisher p':>9s}")
    for g in gammas + ["all"]:
        ks = [k for k in cells if g == "all" or k[3] == g]
        gl = [learns[k] for k in ks if ending[k] == "goal"]
        tl = [learns[k] for k in ks if ending[k] != "goal"]
        try:
            from scipy.stats import fisher_exact
            p = fisher_exact([[sum(gl), len(gl) - sum(gl)], [sum(tl), len(tl) - sum(tl)]])[1] if gl and tl else float("nan")
        except ImportError:
            p = float("nan")
        gs = "all" if g == "all" else f"{g:g}"
        print(f"{gs:>7s}  {sum(gl):>10d} of {len(gl):<4d} ({sum(gl) / max(len(gl), 1):4.0%})"
              f"  {sum(tl):>10d} of {len(tl):<4d} ({sum(tl) / max(len(tl), 1):4.0%})  {p:9.2g}")
    exc = sorted(k for k in cells if ending[k] != "goal" and learns[k])
    print(f"learned although the rule says trap: {len(exc)}" + (": " + ", ".join(
        f"{w} step {s:g} {k}x gamma {g:g}" for w, s, k, g in exc[:8]) + (" ..." if len(exc) > 8 else "") if exc else ""))

    print("\n2. Variants whose prediction changes between two gammas: does their learning change with it?")
    for g1, g2 in [(x, y) for i, x in enumerate(gammas) for y in gammas[i + 1:]]:
        flips = [(w, s, k) for (w, s, k, g) in cells if g == g1 and (w, s, k, g2) in cells
                 and (ending[(w, s, k, g1)] == "goal") != (ending[(w, s, k, g2)] == "goal")]
        agree = against = 0
        for w, s, k in flips:
            ga, gb = (g1, g2) if ending[(w, s, k, g1)] == "goal" else (g2, g1)     # ga: goal predicted
            la, lb = learns[(w, s, k, ga)], learns[(w, s, k, gb)]
            agree += la and not lb
            against += lb and not la
        same = len(flips) - agree - against
        print(f"  gamma {g1:g} vs {g2:g}: {len(flips):3d} variants change prediction; learning changes with it"
              f" in {agree}, against it in {against}, no change in {same}"
              + (f" (sign test p = {_sign_p(agree, against):.2g})" if agree + against else ""))

    print("\n   Control for learning speed (a higher gamma also slows learning): among the variants that learn at")
    print("   the lower gamma, how many stop at the higher one, when the prediction flips goal -> trap vs when the")
    print("   goal stays the best ending at both (control)?")
    variants3 = sorted({k[:3] for k in cells})
    for g1, g2 in [(x, y) for i, x in enumerate(gammas) for y in gammas[i + 1:]]:
        both = [v for v in variants3 if v + (g1,) in cells and v + (g2,) in cells]
        flip = [v for v in both if ending[v + (g1,)] == "goal" and ending[v + (g2,)] != "goal" and learns[v + (g1,)]]
        ctrl = [v for v in both if ending[v + (g1,)] == "goal" and ending[v + (g2,)] == "goal" and learns[v + (g1,)]]
        gain = sum(learns[v + (g2,)] and not learns[v + (g1,)] for v in both
                   if ending[v + (g1,)] == "goal" and ending[v + (g2,)] == "goal")
        rev = [v for v in both if ending[v + (g1,)] != "goal" and ending[v + (g2,)] == "goal"]
        fs, cs = sum(not learns[v + (g2,)] for v in flip), sum(not learns[v + (g2,)] for v in ctrl)
        line = f"  gamma {g1:g} -> {g2:g}: stop learning: goal -> trap {fs}/{len(flip)}"
        line += f" ({fs / len(flip):.0%})" if flip else ""
        line += f", control {cs}/{len(ctrl)}" + (f" ({cs / len(ctrl):.0%})" if ctrl else "")
        if flip and ctrl:
            try:
                from scipy.stats import fisher_exact
                line += f", Fisher p = {fisher_exact([[fs, len(flip) - fs], [cs, len(ctrl) - cs]])[1]:.2g}"
            except ImportError:
                pass
        line += f"; control variants that start learning at {g2:g}: {gain}"
        line += f"; trap -> goal: {sum(learns[v + (g2,)] for v in rev)} of {len(rev)} learn at {g2:g}"
        print(line)

    print("\n3. Share of winners that learn, by step penalty, size and gamma (in brackets: share for which "
          "the rule says the goal is best)")
    for k in scales:
        print(f"  {k}x" + "".join(f"{'gamma ' + format(g, 'g'):>18s}" for g in gammas))
        for s in steps:
            row = []
            for g in gammas:
                ks = [c for c in cells if c[1] == s and c[2] == k and c[3] == g]
                if ks:
                    row.append(f"{sum(learns[c] for c in ks) / len(ks):6.0%} ({sum(ending[c] == 'goal' for c in ks) / len(ks):4.0%})")
                else:
                    row.append(f"{'-':>18s}")
            print(f"  step {s:+.1f}" + "".join(f"{x:>18s}" for x in row))
    if a.csv is None and os.path.exists(os.path.join(OUT, "run_info.json")):
        info = json.load(open(os.path.join(OUT, "run_info.json")))
        print(f"\n(run with Python {info.get('python')}, started {info.get('started')})")


def main():
    global OUT, PRED_CSV, RUNS_CSV
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirs", nargs="+", default=[SNAP],
                   help="folder(s) with the runs whose winners are used (default: 2026-11-26_scaling)")
    p.add_argument("--out", default=OUT, help="output folder (default: results/discount)")
    p.add_argument("--gammas", nargs="+", type=float, default=[0.90, 0.95, 0.99])
    p.add_argument("--steps", nargs="+", type=float, default=[-0.5, -0.6, -0.7, -0.8, -1.0])
    p.add_argument("--progress", type=float, default=0.1)
    p.add_argument("--scales", nargs="+", type=int, default=[2, 3], choices=sorted(transfer.SCALED))
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--runs", nargs="+", type=int, help="only the winners of these runs (default: all 10)")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--csv", help="--analyze: the discount.csv to read (default: results/discount/discount.csv)")
    a = p.parse_args()
    OUT, PRED_CSV, RUNS_CSV = a.out, os.path.join(a.out, "predictions.csv"), os.path.join(a.out, "discount.csv")
    if a.analyze:
        analyze(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
