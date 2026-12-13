"""Compare the multi-maze conditions with the single-maze runs, as fixed in multimaze/README.md
("The experiment"). Conditions whose folders do not exist yet are skipped.

    python multimaze/compare_conditions.py                    # all conditions that exist
    python multimaze/compare_conditions.py --out results/multimaze/comparison
    python multimaze/compare_conditions.py --dir results/2026-12-13_multimaze      # from the snapshot

Main outcomes (unit = one run, its winner):
    O1  mean episodes to 90% on the 3x copy (archive test: 20 fresh seeds 8000-8019, 1500 episodes)
    O2  the same on the 4x copy (2000 episodes); a seed that never reaches 90% counts 2 x episodes
    O3  mean over the 5 unseen random mazes of the mean over 30 fresh seeds (1000-1029, 500 episodes)
Each condition vs Single: two-sided Mann-Whitney U, A12 = P(condition winner needs fewer episodes),
the three algorithms pooled, Holm over all main tests of the conditions present (9 when all three
multi-maze conditions are there).

Secondary (as listed in the plan): the same tests per algorithm; the 1x cost; every winner vs B1 on
3x and 4x; the share of map elites that learn each size; the winners' genes and rule margins.
"""
import argparse
import csv
import json
import os
import statistics as st
import sys
from collections import defaultdict

from scipy.stats import mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import evolve  # noqa: E402

SINGLE = "results/2026-12-03_hpc30"
CONDITIONS = {
    "Single": dict(evo=f"{SINGLE}/evolution", reeval=f"{SINGLE}/reevaluation.csv",
                   arch=f"{SINGLE}/scaling/archive_pick/test.csv",
                   transfer=f"{SINGLE}/scaling/transfer/transfer.csv", rule=f"{SINGLE}/scaling/rule/rule.csv"),
}
for name, s in (("Layouts", "A"), ("Sizes", "S"), ("Both", "B")):
    CONDITIONS[name] = dict(evo=f"results/multimaze/{s}/evolution", reeval=f"results/multimaze/{s}/reevaluation.csv",
                            arch=f"results/scaling/archive_pick_mm_{s}/test.csv",
                            transfer=f"results/scaling/transfer_mm_{s}/transfer.csv",
                            rule=f"results/scaling/rule_mm_{s}/rule.csv")



def use_dir(d):
    """Read the multi-maze conditions from a snapshot folder: <d>/<set>/ and <d>/scaling/*_mm_<set>/."""
    for name, s in (("Layouts", "A"), ("Sizes", "S"), ("Both", "B")):
        CONDITIONS[name] = dict(evo=f"{d}/{s}/evolution", reeval=f"{d}/{s}/reevaluation.csv",
                                arch=f"{d}/scaling/archive_pick_mm_{s}/test.csv",
                                transfer=f"{d}/scaling/transfer_mm_{s}/transfer.csv",
                                rule=f"{d}/scaling/rule_mm_{s}/rule.csv")


ALGOS = {"mapelites": "ME", "de": "DE", "random": "RS"}
UNSEEN = ["unseen_6x8", "unseen_7x7", "unseen_9x7", "unseen_11x8", "unseen_12x10"]
B1 = "B1_immediate_reward_punish"
GENES = ["trap", "wall", "step", "progress", "delay"]


def a12(x, y):
    """P(a value of x is smaller than a value of y) + half the ties: for episodes, the chance that
    x needs fewer episodes than y."""
    return sum((a < b) + 0.5 * (a == b) for a in x for b in y) / (len(x) * len(y))


def mwu(x, y):
    return mannwhitneyu(x, y, alternative="two-sided").pvalue


def holm(ps):
    """Holm-adjusted p-values, same order as ps."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def path(p):
    return os.path.join(ROOT, p)


def load(cond):
    c = CONDITIONS[cond]
    d = {"runs": {}}
    for f in sorted(os.listdir(path(c["evo"]))):
        if f.endswith(".json"):
            r = json.load(open(path(os.path.join(c["evo"], f))))
            d["runs"][(r["algo"], r["run"])] = r
    # fresh-seed re-evaluation: (scheme, maze) -> mean n90 over the seeds
    rv = defaultdict(list)
    for r in csv.DictReader(open(path(c["reeval"]))):
        rv[(r["scheme"], r["maze"])].append(float(r["episodes_to_90"]))
    d["reeval"] = {k: st.mean(v) for k, v in rv.items()}
    d["reeval_seeds"] = {k: len(v) for k, v in rv.items()}
    # archive test (3x, 4x): (algo, run, scale) -> list of n90 over the seeds; baselines too
    ar, base = defaultdict(list), defaultdict(list)
    if os.path.exists(path(c["arch"])):
        for r in csv.DictReader(open(path(c["arch"]))):
            tag, scale, n = r["tag"], int(r["scale"]), float(r["n90"])
            if tag.endswith(" winner") or tag.endswith(" pick"):
                algo = {v: k for k, v in ALGOS.items()}[tag.split()[0]]
                kind = tag.split()[1]
                key = (algo, int(r["candidate"].split("|")[1]), scale) if kind == "winner" else (kind, algo, r["candidate"], scale)
                ar[key].append((int(r["seed"]), n))
            elif " " not in tag:
                base[(tag, scale)].append((int(r["seed"]), n))
    d["arch"] = {k: [n for _, n in sorted(v)] for k, v in ar.items()}
    d["arch_base"] = {k: [n for _, n in sorted(v)] for k, v in base.items()}
    d["has_arch"] = bool(ar)
    return d


def outcome(d, algo, run, name):
    if name == "O1":
        return st.mean(d["arch"][(algo, run, 3)])
    if name == "O2":
        return st.mean(d["arch"][(algo, run, 4)])
    if name == "O3":
        return st.mean(d["reeval"][(f"{algo}_run{run}", m)] for m in UNSEEN)
    if name == "1x":
        return d["reeval"][(f"{algo}_run{run}", "dyna_9x6_3traps")]
    if name.startswith("maze:"):
        return d["reeval"][(f"{algo}_run{run}", name[5:])]
    raise ValueError(name)


def values(d, name, algos=None):
    return [outcome(d, a, r, name) for (a, r) in sorted(d["runs"]) if algos is None or a in algos]


def line(label, x, y, p, padj=None):
    s = (f"  {label:30s} {st.median(x):7.1f} (n={len(x):2d})   Single {st.median(y):7.1f} (n={len(y):2d})"
         f"   A12={a12(x, y):.2f}  p={p:.3g}")
    return s + (f"  Holm p={padj:.3g}" if padj is not None else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="folder for main.csv and secondary.csv (optional)")
    ap.add_argument("--dir", default=None, help="snapshot folder with the multi-maze results (default: the working folders)")
    args = ap.parse_args()
    if args.dir:
        use_dir(args.dir)

    present = [c for c in CONDITIONS if os.path.isdir(path(CONDITIONS[c]["evo"]))]
    data = {c: load(c) for c in present}
    S = data["Single"]
    others = [c for c in present if c != "Single"]
    print("conditions:", ", ".join(f"{c} ({len(data[c]['runs'])} runs)" for c in present))

    # checks: same seeds, identical baselines (same code and Python behaviour)
    for c in others:
        d = data[c]
        same = [k for k in d["reeval"] if not k[0].split("_run")[0] in ALGOS and k in S["reeval"]]
        diff = [k for k in same if d["reeval"][k] != S["reeval"][k]]
        bdiff = [k for k in d["arch_base"] if k in S["arch_base"] and d["arch_base"][k] != S["arch_base"][k]]
        seeds = set(d["reeval_seeds"].values())
        print(f"check {c}: baselines identical to Single: re-evaluation {len(same) - len(diff)}/{len(same)}, "
              f"archive test {len(d['arch_base']) - len(bdiff)}/{len(d['arch_base'])}; seeds per maze {sorted(seeds)}; "
              f"archive test present: {d['has_arch']}")

    # ---- main tests
    print("\n=== MAIN: each condition vs Single, algorithms pooled; A12 > 0.5 = condition faster ===")
    rows = []
    for c in others:
        for o in ("O1", "O2", "O3"):
            if o in ("O1", "O2") and not data[c]["has_arch"]:
                continue
            x, y = values(data[c], o), values(S, o)
            rows.append(dict(condition=c, outcome=o, median=st.median(x), median_single=st.median(y),
                             n=len(x), n_single=len(y), A12=a12(x, y), p=mwu(x, y)))
    for r, pa in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = pa
    names = {"O1": "O1 3x copy", "O2": "O2 4x copy", "O3": "O3 unseen mazes (mean of 5)"}
    for c in others:
        print(c)
        for r in rows:
            if r["condition"] == c:
                x, y = values(data[c], r["outcome"]), values(S, r["outcome"])
                print(line(names[r["outcome"]], x, y, r["p"], r["p_holm"]))
    print(f"  (Holm over the {len(rows)} main tests present; the plan's family is 9 when Layouts, Sizes and Both are all there)")

    # ---- secondary
    sec = []
    print("\n=== SECONDARY 1: per algorithm (Holm over all per-algorithm tests present) ===")
    tests = []
    for c in others:
        for o in ("O1", "O2", "O3"):
            if o in ("O1", "O2") and not data[c]["has_arch"]:
                continue
            for a, lab in ALGOS.items():
                x, y = values(data[c], o, [a]), values(S, o, [a])
                tests.append((c, o, lab, x, y, mwu(x, y)))
    for (c, o, lab, x, y, p), pa in zip(tests, holm([t[-1] for t in tests])):
        print(line(f"{c} {lab} {names[o][:14]}", x, y, p, pa))
        sec.append(dict(analysis="per algorithm", condition=c, item=f"{lab} {o}", median=st.median(x),
                        median_single=st.median(y), A12=a12(x, y), p=p, p_holm=pa))

    print("\n=== SECONDARY 2: the 2x2 contrasts (A12 > 0.5 = first condition faster) ===")
    for c1, c2, outs in (("Both", "Layouts", ("O1", "O2")), ("Both", "Sizes", ("O3",)),
                         ("Sizes", "Layouts", ("O1", "O2", "O3"))):
        if c1 in data and c2 in data:
            for o in outs:
                x, y = values(data[c1], o), values(data[c2], o)
                p = mwu(x, y)
                print(f"  {c1} vs {c2} {names[o]:28s} {st.median(x):7.1f} vs {st.median(y):7.1f}   A12={a12(x, y):.2f}  p={p:.3g}")
                sec.append(dict(analysis="2x2 contrast", condition=f"{c1} vs {c2}", item=o, median=st.median(x),
                                median_single=st.median(y), A12=a12(x, y), p=p, p_holm=""))

    print("\n=== SECONDARY 3: two remedies with the 2x copy: Sizes winners vs picks from the single-maze maps ===")
    if "Sizes" in data and data["Sizes"]["has_arch"]:
        for scale, o in ((3, "O1"), (4, "O2")):
            x = values(data["Sizes"], o)
            for lab, algos in (("ME pick", ["mapelites"]), ("RS pick", ["random"]), ("ME+RS picks", ["mapelites", "random"])):
                y = [st.mean(v) for k, v in S["arch"].items() if len(k) == 4 and k[1] in algos and k[3] == scale]
                w = [st.mean(v) for k, v in S["arch"].items() if len(k) == 3 and k[0] in algos and k[2] == scale]
                p = mwu(x, y)
                print(f"  {scale}x  Sizes winners {st.median(x):6.1f} (n={len(x)})  vs single-maze {lab:11s} {st.median(y):6.1f} (n={len(y)})"
                      f"   A12={a12(x, y):.2f}  p={p:.3g}   [single-maze winners of the same algorithms {st.median(w):6.1f}]")
                sec.append(dict(analysis="Sizes vs picks", condition="Sizes", item=f"{scale}x vs {lab}", median=st.median(x),
                                median_single=st.median(y), A12=a12(x, y), p=p, p_holm=""))

    print("\n=== SECONDARY 5: cost on the 1x training maze, and the other test mazes (fresh seeds, 500 episodes) ===")
    for c in others:
        for m in ["1x", "maze:dyna_18x12_3traps", "maze:dyna_27x18_3traps"] + [f"maze:{u}" for u in UNSEEN] + \
                 ["maze:dyna_9x6_2traps", "maze:dyna_9x6", "maze:lava_7x5", "maze:maze_8x8", "maze:maze_10x10"]:
            x, y = values(data[c], m), values(S, m)
            p = mwu(x, y)
            print(line(f"{c} {m.replace('maze:', '')}", x, y, p))
            sec.append(dict(analysis="test mazes", condition=c, item=m.replace("maze:", ""), median=st.median(x),
                            median_single=st.median(y), A12=a12(x, y), p=p, p_holm=""))

    print("\n=== SECONDARY 4: every winner vs B1 on 3x and 4x (Mann-Whitney over the 20 seeds, Holm per condition) ===")
    for c in present:
        d = data[c]
        if not d["has_arch"]:
            continue
        res = []
        for scale in (3, 4):
            b = d["arch_base"][(B1, scale)]
            for (a, r) in sorted(d["runs"]):
                w = d["arch"][(a, r, scale)]
                res.append((scale, st.mean(w) - st.mean(b), mwu(w, b)))
        adj = holm([x[2] for x in res])
        for scale in (3, 4):
            sel = [(diff, pa) for (s, diff, _), pa in zip(res, adj) if s == scale]
            fast = sum(1 for diff, pa in sel if pa < 0.05 and diff < 0)
            slow = sum(1 for diff, pa in sel if pa < 0.05 and diff > 0)
            print(f"  {c:8s} {scale}x: faster than B1 {fast:2d}, no difference {len(sel) - fast - slow:2d}, "
                  f"slower {slow:2d}   (B1 mean {st.mean(d['arch_base'][(B1, scale)]):.0f} episodes)")
            sec.append(dict(analysis="winners vs B1", condition=c, item=f"{scale}x", median=fast, median_single=slow,
                            A12="", p="", p_holm=""))

    print("\n=== SECONDARY 6: map elites that learn each size (transfer test, >= 8 of 10 seeds), per run ===")
    share = {}
    for c in present:
        f = path(CONDITIONS[c]["transfer"])
        if not os.path.exists(f):
            continue
        learned = defaultdict(lambda: defaultdict(int))
        for r in csv.DictReader(open(f)):
            if r["kind"] == "elite":
                learned[(r["algo"], int(r["run"]), r["candidate"])][int(r["scale"])] += r["learned"] == "True"
        per = defaultdict(lambda: defaultdict(list))
        for (a, run, _), by in learned.items():
            for scale, k in by.items():
                per[(a, scale)][run].append(k >= 8)
        share[c] = {key: {run: sum(v) / len(v) for run, v in runs.items()} for key, runs in per.items()}
        share[c]["n"] = {a: st.median([sum(1 for (aa, rr, _) in learned if aa == a and rr == run)
                                       for run in {rr for (aa, rr, _) in learned if aa == a}]) for a in ("mapelites", "random")}
    for c in others:
        if c not in share:
            continue
        for a in ("mapelites", "random"):
            for scale in (1, 2, 3, 4):
                x, y = list(share[c][(a, scale)].values()), list(share["Single"][(a, scale)].values())
                p = mwu(x, y) if len(set(x + y)) > 1 else 1.0
                print(f"  {c:8s} {ALGOS[a]} {scale}x: median share {st.median(x):.2f} (elites per run {share[c]['n'][a]:.0f})"
                      f"   Single {st.median(y):.2f} ({share['Single']['n'][a]:.0f})   A12={1 - a12(x, y):.2f}  p={p:.3g}")

    print("\n=== SECONDARY 7: winners' genes and the rule's goal margin (margin = goal return - best other ending) ===")
    def genes(d):
        return {k: evolve.decode_run(r) for k, r in d["runs"].items()}
    gs = genes(S)
    for c in others:
        gc = genes(data[c])
        for g in GENES:
            x, y = [getattr(s, g) for s in gc.values()], [getattr(s, g) for s in gs.values()]
            p = mwu(x, y) if len(set(x + y)) > 1 else 1.0
            print(f"  {c:8s} {g:9s} median {st.median(x):6.2f}   Single {st.median(y):6.2f}   p={p:.3g}")
        for scale in (1, 2, 3, 4):
            m = {}
            for cc in (c, "Single"):
                f = path(CONDITIONS[cc]["rule"])
                m[cc] = [float(r["margin"]) for r in csv.DictReader(open(f)) if r["kind"] == "winner" and int(r["scale"]) == scale]
            p = mwu(m[c], m["Single"])
            print(f"  {c:8s} goal margin {scale}x: median {st.median(m[c]):6.2f}   Single {st.median(m['Single']):6.2f}   p={p:.3g}")

    if args.out:
        os.makedirs(path(args.out), exist_ok=True)
        for name, rr in (("main.csv", rows), ("secondary.csv", sec)):
            with open(path(os.path.join(args.out, name)), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
                w.writeheader()
                w.writerows(rr)
        print(f"\nsaved {args.out}/main.csv and secondary.csv")


if __name__ == "__main__":
    main()
