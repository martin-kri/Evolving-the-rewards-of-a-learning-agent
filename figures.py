"""The four figures of the report. Reads the files in results/ and writes PDF files.

    python figures.py --out figures

(1) the maze, (2) RQ1: evolution curves and box plots, (3) the maps, (4) RQ2: bigger mazes.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import ALGOS as ALGO_SHORT              # short names in the result files
from gridmaze import LAYOUTS, TRAIN_MAZE, scale_layout
from rq2 import FOUR as OTHER_MAZES

ALGOS = ["de", "mapelites", "random"]
NAMES = {"de": "DE", "mapelites": "MAP-Elites", "random": "Random search"}
COLORS = {"de": "#d9601a", "mapelites": "#2a6fbb", "random": "#1b8a6b"}
LINES = {"de": "-", "mapelites": "--", "random": ":"}
SMALL = 7.5

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
                     "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": SMALL,
                     "ytick.labelsize": SMALL, "legend.fontsize": SMALL, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def mean_se(values):
    """Mean and standard error of a list of numbers."""
    values = np.asarray(values, dtype=float)
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def scheme_means(path, column, **wanted):
    """Mean of a column over the seeds, for every scheme in the rows where the other columns are as wanted."""
    values = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if all(row[k] == str(v) for k, v in wanted.items()):
                values[row["scheme"]].append(float(row[column] == "True") if column == "learned" else float(row[column]))
    return values


# ---------------------------------------------------------------- figure 1
def draw_maze(ax, rows, k):
    """k = 1: the maze itself, k = 4: the enlarged copy."""
    grid = scale_layout(rows, k) if k > 1 else rows
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            color = {"#": "#3a3a3a", "T": "#f6c9c4"}.get(ch, "#efede9")
            ax.add_patch(Rectangle((c, len(grid) - 1 - r), 1, 1, facecolor=color, edgecolor="white",
                                   lw=0.8 if k == 1 else 0.25))
            if ch in "SG":                               # keep the letter inside the maze, also at the edge
                x = min(max(c + 0.5, 0.45 * k), len(grid[0]) - 0.45 * k)
                y = min(max(len(grid) - 0.5 - r, 0.45 * k), len(grid) - 0.45 * k)
                ax.text(x, y, ch, ha="center", va="center", fontsize=8.5, fontweight="bold")
    for r, row in enumerate(rows):                       # one cross per trap
        for c, ch in enumerate(row):
            if ch == "T":
                ax.plot((c + 0.5) * k, len(grid) - (r + 0.5) * k, marker="x", color="#b3261e", ms=6, mew=1.3)
    ax.set_xlim(-0.1, len(grid[0]) + 0.1)
    ax.set_ylim(-0.1, len(grid) + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")


def figure_maze():
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.32))
    fig.subplots_adjust(left=0, right=1, top=0.86, bottom=0, wspace=0.06)
    draw_maze(ax[0], LAYOUTS[TRAIN_MAZE], 1)
    draw_maze(ax[1], LAYOUTS[TRAIN_MAZE], 4)
    ax[0].set_title("(a) Training maze (1×)")
    ax[1].set_title("(b) 4× copy")
    return fig


# ---------------------------------------------------------------- figure 2
def figure_rq1(runs, retest):
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.95), layout="constrained", width_ratios=[1.05, 1])
    x = np.arange(1, 5001)
    for a in ALGOS:
        best = np.array([[h[1] for h in r["history"]] for r in runs if r["algo"] == a])     # runs x evaluations
        mean, se = best.mean(axis=0), best.std(axis=0, ddof=1) / np.sqrt(len(best))
        ax[0].plot(x, mean, color=COLORS[a], ls=LINES[a], lw=1.5, label=NAMES[a])
        ax[0].fill_between(x, mean - se, mean + se, color=COLORS[a], alpha=0.25, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_xlim(50, 5000)
    ax[0].set_ylim(75, 255)
    ax[0].set_xticks([100, 1000, 5000], ["100", "1000", "5000"])
    ax[0].minorticks_off()
    ax[0].set_xlabel("Evaluations")
    ax[0].set_ylabel("Episodes to 90% success")
    ax[0].set_title("(a) Score during evolution")
    ax[0].legend(loc="upper right", handlelength=1.9, borderaxespad=0.1)

    winners = [[np.mean(v) for s, v in retest.items() if s.startswith(ALGO_SHORT[a])] for a in ALGOS]
    boxes = ax[1].boxplot(winners, widths=0.55, patch_artist=True, medianprops=dict(color="black", lw=1.3),
                          flierprops=dict(marker=".", ms=3), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for box, a in zip(boxes["boxes"], ALGOS):
        box.set(facecolor=COLORS[a], alpha=0.55, lw=0.8)
    for name, label, ls in ((HAND, "Hand-made", "-"), (TUNED, "Tuned hand-made", "--")):
        y = np.mean(retest[name])
        ax[1].axhline(y, color="#333333", lw=1, ls=ls, zorder=0)
        ax[1].text(3.5, y + 3 if name == HAND else 101, label, ha="right", va="bottom" if name == HAND else "top", fontsize=SMALL)
    ax[1].set_xticks([1, 2, 3], ["DE", "MAP-\nElites", "Random\nsearch"])
    ax[1].set_ylim(75, 255)
    ax[1].set_title("(b) Winners, fresh seeds")
    return fig


# ---------------------------------------------------------------- figure 3
def qd_score(run):
    """Sum of (1000 - fitness) over the filled cells of a map. 1000 = never learned."""
    return sum(1000 - e["fitness"] for e in run["archive"])


def figure_maps(runs):
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.95), layout="constrained", sharey=True)
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("#e4e4e4")
    for a, algo in zip(ax, ("mapelites", "random")):
        ranked = sorted((r for r in runs if r["algo"] == algo), key=qd_score)
        run = ranked[len(ranked) // 2]                   # the run with the median QD score
        grid = np.full((10, 10), np.nan)
        for e in run["archive"]:
            grid[e["cell"][0], e["cell"][1]] = e["fitness"]
        image = a.imshow(np.ma.masked_invalid(grid), origin="lower", extent=(0, 30, 0, 100), aspect="auto",
                         cmap=cmap, norm=mpl.colors.LogNorm(90, 1000))
        print(f"{algo}: run {run['run']}, {len(run['archive'])} cells, QD score {qd_score(run):.0f}")
        a.set_title(("(a) " if algo == "mapelites" else "(b) ") + NAMES[algo])
        a.set_xticks([0, 6, 12, 18, 24, 30])
        a.spines[["top", "right"]].set_visible(True)
    ax[0].set_ylabel("Punishment (% of feedback)")
    fig.supxlabel("Mean delay of the feedback (steps)", fontsize=8.5)
    bar = fig.colorbar(image, ax=ax, label="Episodes to 90% success")
    bar.set_ticks([100, 200, 400, 1000], labels=["100", "200", "400", "1000"])
    bar.ax.minorticks_off()
    return fig


# ---------------------------------------------------------------- figure 4
def figure_size(path):
    # version, label, colour, marker, marker size, marker fill (None = the colour), line style
    versions = [("no_cost", "evolved, no step cost", "#d9601a", "s", 6, "white", ":"),
                ("unchanged", "evolved", "#2a6fbb", "o", 3.6, None, "-"),
                ("cost_div_k", "evolved, step cost / size", "#1b8a6b", "^", 3.6, None, "-"),
                ("hand", "hand-made", "#333333", "D", 3.6, None, "--")]
    sizes = [1, 2, 3, 4]
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.1), layout="constrained")
    for version, label, color, marker, size, fill, ls in versions:
        for a, mazes, column in ((ax[0], [TRAIN_MAZE], "n90"), (ax[1], OTHER_MAZES, "learned")):
            means, errors = [], []
            shown = sizes if a is ax[0] else sizes[1:]   # 1x: two of the other mazes are too narrow for 90% success
            for k in shown:
                v = "unchanged" if version == "hand" or (version == "cost_div_k" and k == 1) else version
                per_maze = [scheme_means(path, column, layout=m, size=k, variant=v) for m in mazes]
                if version == "hand":                    # one scheme: standard error over its seeds
                    m, se = mean_se(np.mean([p[HAND] for p in per_maze], axis=0))
                else:                                    # 60 winners: standard error over the winners
                    winners = [s for s in per_maze[0] if s not in (HAND, TUNED)]
                    m, se = mean_se([np.mean([np.mean(p[s]) for p in per_maze]) for s in winners])
                factor = 100 if column == "learned" else 1
                means.append(m * factor)
                errors.append(se * factor)
            a.errorbar(shown, means, yerr=errors, color=color, marker=marker, ls=ls, lw=1.4, ms=size, mfc=fill or color,
                       capsize=2, elinewidth=0.9)
            print(version, column, np.round(means, 1), np.round(errors, 1))
    ax[0].set_title("(a) Training maze")
    ax[0].set_ylabel("Episodes to 90% success")
    ax[0].set_ylim(90, 335)
    ax[1].set_title("(b) Four other mazes")
    ax[1].set_ylabel("Seeds that learn (%)")
    ax[1].set_ylim(30, 104)
    for a in ax:
        a.set_xticks(sizes, ["1×", "2×", "3×", "4×"])
        a.set_xlim(0.7, 4.3)
    fig.supxlabel("Maze size", fontsize=8.5)
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ls=ls, lw=1.4, ms=ms, mfc=f or c, label=l)
                        for _, l, c, m, ms, f, ls in versions],
               loc="outside upper center", ncols=2, columnspacing=1.2, handlelength=2.4)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [json.load(open(f)) for f in sorted(glob.glob(EVOLUTION))]
    figures = {"fig_maze": figure_maze(), "fig_rq1": figure_rq1(runs, scheme_means(RETEST, "n90")),
               "fig_maps": figure_maps(runs), "fig_size": figure_size(STEP_COST)}
    for name, fig in figures.items():
        fig.savefig(os.path.join(a.out, name + ".pdf"))
        plt.close(fig)


# paths and names in the result files
EVOLUTION = "results/evolution_runs_30-59/*.json"
RETEST = "results/rq1_retest.csv"
STEP_COST = "results/rq2_step_cost.csv"
HAND, TUNED = "B1", "tunedB1"

if __name__ == "__main__":
    main()
