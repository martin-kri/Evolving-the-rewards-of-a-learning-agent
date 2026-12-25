"""Figures for the report, made from the final results snapshot (results/2026-12-03_hpc30).

Usage (from the repository folder):
    python <this script> --data results/2026-12-03_hpc30 --out <report>/figures
Needs numpy, pandas, matplotlib.
"""
import argparse
import glob
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle

mpl.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})

# categorical slots (fixed order): MAP-Elites, DE, random search; hand-made schemes in grey
C = {"mapelites": "#257de0", "de": "#f47230", "random": "#00b894"}
NAME = {"mapelites": "MAP-Elites", "de": "DE", "random": "Random search"}
ABBR = {"mapelites": "ME", "de": "DE", "random": "RS"}
GREY, DARK, TRAPC = "#8c8c8c", "#3a3a3a", "#ec4647"
VIOLET = "#6a4ce2"

MAZE = [".....T.#G",
        "..#....#.",
        "S.#....#.",
        "..#..T...",
        ".....#...",
        "..T......"]


def panel_label(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def draw_maze(ax):
    H, W = len(MAZE), len(MAZE[0])
    for r, row in enumerate(MAZE):
        for c, ch in enumerate(row):
            y = H - 1 - r
            face = {"#": DARK, "T": "#fbd5d5"}.get(ch, "#f1efec")
            ax.add_patch(Rectangle((c, y), 1, 1, facecolor=face, edgecolor="white", lw=0.8))
            if ch == "T":
                ax.plot([c + .25, c + .75], [y + .25, y + .75], color=TRAPC, lw=1.0)
                ax.plot([c + .25, c + .75], [y + .75, y + .25], color=TRAPC, lw=1.0)
            if ch in "SG":
                ax.text(c + .5, y + .5, ch, ha="center", va="center", fontsize=8, fontweight="bold")
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


def archive_grid(run):
    g = np.full((10, 10), np.nan)
    ok = np.zeros((10, 10), bool)
    for e in run["archive"]:
        i, j = e["cell"]
        g[i, j] = e["fitness"]
        ok[i, j] = e["converged"] == len(e["n90"])
    return g, ok


def best_cell(run):
    b = run["best"]
    i = min(9, int(b["punishment_share"] * 10))
    j = min(9, int(b["mean_feedback_delay"] / 30 * 10))
    return i, j


def draw_archive(ax, run, cmap, norm, title):
    g, ok = archive_grid(run)
    ax.add_patch(Rectangle((0, 0), 10, 10, facecolor="white", edgecolor="#cccccc", lw=0.5))
    for i in range(10):
        for j in range(10):
            if not np.isnan(g[i, j]):
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cmap(norm(g[i, j])), edgecolor="white", lw=0.5))
                if not ok[i, j]:
                    ax.plot(j + .5, i + .5, "o", ms=1.6, color="white")
    bi, bj = best_cell(run)
    ax.add_patch(Rectangle((bj, bi), 1, 1, fill=False, edgecolor=C["de"], lw=1.1))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal")
    ax.set_xticks([0, 5, 10]); ax.set_xticklabels(["0", "15", "30"])
    ax.set_yticks([0, 5, 10]); ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel("mean feedback delay (steps)")
    ax.set_title(title, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)


def convergence(evo_dir):
    best, cells = {}, {}
    for f in glob.glob(os.path.join(evo_dir, "*.json")):
        r = json.load(open(f))
        b = np.full(5000, np.nan); c = np.full(5000, np.nan)
        for e in r["history"]:
            if e[0] <= 5000:
                b[e[0] - 1] = e[1]
                if e[2] is not None:
                    c[e[0] - 1] = e[2]
        b = pd.Series(b).ffill().values; c = pd.Series(c).ffill().values
        best.setdefault(r["algo"], []).append(b); cells.setdefault(r["algo"], []).append(c)
    return {a: np.array(v) for a, v in best.items()}, {a: np.array(v) for a, v in cells.items()}


def fig1(data, out):
    runs = {a: json.load(open(os.path.join(data, "evolution", f"{a}_run7.json"))) for a in ("mapelites", "random", "de")}
    bounds = [80, 100, 120, 150, 200, 300, 500, 1000]
    cmap = ListedColormap(plt.get_cmap("Blues_r")(np.linspace(0.05, 0.85, len(bounds) - 1)))
    norm = BoundaryNorm(bounds, cmap.N)
    best, cells = convergence(os.path.join(data, "evolution"))

    fig = plt.figure(figsize=(7.16, 1.78))
    gl = fig.add_gridspec(1, 4, width_ratios=[1.2, 1, 1, 0.06], wspace=0.40,
                          left=0.012, right=0.57, bottom=0.24, top=0.86)
    gr = fig.add_gridspec(1, 2, wspace=0.40, left=0.675, right=0.995, bottom=0.24, top=0.86)
    ax = fig.add_subplot(gl[0]); draw_maze(ax); ax.set_title("(a) training maze (9×6)", pad=3)
    ax1 = fig.add_subplot(gl[1]); draw_archive(ax1, runs["mapelites"], cmap, norm, "(b) MAP-Elites map")
    ax1.set_ylabel("punishment share", labelpad=1)
    ax2 = fig.add_subplot(gl[2]); draw_archive(ax2, runs["random"], cmap, norm, "(c) random-search map")
    ax2.set_yticklabels([])
    cax = fig.add_subplot(gl[3])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[80, 100, 150, 200, 300, 500, 1000])
    cb.ax.tick_params(labelsize=5.5, length=1.5); cb.outline.set_linewidth(0.4)
    cb.set_label("fitness: mean N90", fontsize=6, labelpad=1)
    gs = [None, None, None, None, gr[0], gr[1]]

    ax3 = fig.add_subplot(gs[4]); x = np.arange(1, 5001)
    for a in ("de", "mapelites", "random"):
        m = np.median(best[a], 0); q1, q3 = np.percentile(best[a], [25, 75], 0)
        ax3.fill_between(x, q1, q3, color=C[a], alpha=0.18, lw=0)
        ax3.plot(x, m, color=C[a], lw=1.1, label=ABBR[a])
    ax3.set_xscale("log"); ax3.set_ylim(80, 320); ax3.set_xlim(1, 5000)
    ax3.set_xlabel("fitness evaluations"); ax3.set_ylabel("best fitness so far", labelpad=1)
    ax3.set_title("(d) convergence (30 runs)", pad=3)
    ax3.legend(frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.1)
    ax3.grid(True, which="major", color="#e6e6e6", lw=0.4); ax3.set_axisbelow(True)

    ax4 = fig.add_subplot(gs[5])
    for a in ("mapelites", "random"):
        m = np.median(cells[a], 0); q1, q3 = np.percentile(cells[a], [25, 75], 0)
        ax4.fill_between(x, q1, q3, color=C[a], alpha=0.18, lw=0)
        ax4.plot(x, m, color=C[a], lw=1.1, label=ABBR[a])
    ax4.axhline(1, color=C["de"], lw=1.1, ls=(0, (3, 1.5)))
    ax4.text(4500, 3, "DE final population", color=DARK, fontsize=5.8, ha="right", va="bottom")
    ax4.set_xscale("log"); ax4.set_xlim(1, 5000); ax4.set_ylim(0, 70)
    ax4.set_xlabel("fitness evaluations"); ax4.set_ylabel("cells (of 100)", labelpad=1)
    ax4.set_title("(e) map cells filled", pad=3)
    ax4.legend(frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    ax4.grid(True, which="major", color="#e6e6e6", lw=0.4); ax4.set_axisbelow(True)
    fig.savefig(os.path.join(out, "fig_setup_search.pdf"))
    fig.savefig(os.path.join(out, "fig_setup_search.png"))
    plt.close(fig)


def fig2(data, out):
    s = pd.read_csv(os.path.join(data, "scaling/transfer/summary.csv"))
    sizes = [1, 2, 3, 4]; path = [16, 31, 45, 60]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.78), gridspec_kw=dict(width_ratios=[1, 1, 1.05, 1.05]))
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.27, top=0.88, wspace=0.42)

    ax = axs[0]
    for a in ("mapelites", "random"):
        e = s[(s.kind == "elite") & (s.algo == a)]
        y = [(e[f"learned_{k}x"] >= 0.8).mean() * 100 for k in sizes]
        ax.plot(path, y, "o-", color=C[a], lw=1.1, ms=3, label=f"{ABBR[a]} map elites ({len(e)})")
    w = s[s.kind == "winner"]
    yw = [(w[f"learned_{k}x"] >= 0.8).mean() * 100 for k in sizes]
    ax.plot(path, yw, "s-", color=DARK, lw=1.1, ms=3, label=f"all winners ({len(w)})")
    ax.set_ylim(0, 105); ax.set_xticks(path); ax.set_xticklabels([f"{p}\n({k}×)" for p, k in zip(path, sizes)])
    ax.set_xlabel("shortest path (maze size)", labelpad=1); ax.set_ylabel("schemes that learn (%)", labelpad=1)
    ax.set_title("(a) transfer to bigger copies", pad=3)
    ax.legend(frameon=False, loc="lower left", handlelength=1.3, borderaxespad=0.1)
    ax.grid(True, color="#e6e6e6", lw=0.4); ax.set_axisbelow(True)

    ax = axs[1]
    for a in ("de", "mapelites", "random"):
        g = w[w.algo == a]
        ax.plot(path, [g[f"n90_{k}x"].median() for k in sizes], "o-", color=C[a], lw=1.1, ms=3, label=f"{ABBR[a]} winners")
    base = s[s.kind == "baseline"].set_index("scheme")
    for sch, lab, ls in (("B1_immediate_reward_punish", "B1", "-"), ("A1_immediate_reward_only", "A1", "--"),
                         ("russell_norvig_matched", "R&N", ":")):
        ax.plot(path, [base.loc[sch, f"n90_{k}x"] for k in sizes], color=GREY, lw=1.0, ls=ls, marker="o", ms=2.2)
        ax.text(61.5, base.loc[sch, "n90_4x"], lab, fontsize=6, color="#555555", va="center")
    ax.set_yscale("log"); ax.set_ylim(45, 2200); ax.set_xlim(13, 68)
    ax.set_yticks([100, 200, 500, 1000, 2000]); ax.set_yticklabels(["100", "200", "500", "1000", "2000"])
    ax.set_xticks(path); ax.set_xticklabels([f"{p}\n({k}×)" for p, k in zip(path, sizes)])
    ax.set_xlabel("shortest path (maze size)", labelpad=1); ax.set_ylabel("median episodes to 90%", labelpad=1)
    ax.set_title("(b) learning speed vs. size", pad=3)
    ax.legend(frameon=False, loc="lower right", handlelength=1.3, borderaxespad=0.1)
    ax.grid(True, color="#e6e6e6", lw=0.4); ax.set_axisbelow(True)

    # E2: share of failures that learn with twice the episodes (from e2_retest/analysis.txt)
    ax = axs[2]
    groups = ["delay < 20", "delay ≥ 20"]
    slow = [(775, 1060), (821, 1253)]; trap = [(1, 173), (47, 139)]
    xx = np.arange(2); bw = 0.36
    for k, (vals, col, lab) in enumerate(((slow, GREY, "rule: goal best (too slow)"), (trap, VIOLET, "rule: trap best"))):
        h = [100 * a / b for a, b in vals]
        bars = ax.bar(xx + (k - .5) * bw, h, bw * 0.92, color=col, label=lab)
        for bx, hv, (a, b) in zip(bars, h, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, hv + 2, f"{a}/{b}", ha="center", va="bottom", fontsize=5.3)
    ax.set_xticks(xx); ax.set_xticklabels(groups); ax.set_ylim(0, 108)
    ax.set_ylabel("failures that learn now (%)", labelpad=1)
    ax.set_title("(c) E2: twice the episodes", pad=3)
    ax.legend(frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.4); ax.set_axisbelow(True)

    # E5: of the variants that learn at gamma 0.90, share that stop at a higher gamma
    d = pd.read_csv(os.path.join(data, "e5_discount/discount.csv"))
    g = d.groupby(["winner", "step", "scale", "gamma"]).agg(learn=("learned", "mean"), rule=("rule_ending", "first")).reset_index()
    g["L"] = g.learn >= 0.8
    p = g.pivot_table(index=["winner", "step", "scale"], columns="gamma", values=["L", "rule"], aggfunc="first")
    ax = axs[3]; flips, ctrls = [], []
    for hi in (0.95, 0.99):
        learned = p[("L", 0.9)] == True
        f = learned & (p[("rule", 0.9)] == "goal") & (p[("rule", hi)] != "goal")
        c = learned & (p[("rule", 0.9)] == "goal") & (p[("rule", hi)] == "goal")
        flips.append(((~p[("L", hi)][f].astype(bool)).sum(), f.sum()))
        ctrls.append(((~p[("L", hi)][c].astype(bool)).sum(), c.sum()))
    for k, (vals, col, lab) in enumerate(((ctrls, GREY, "rule stays goal"), (flips, VIOLET, "rule flips to trap"))):
        h = [100 * a / b for a, b in vals]
        bars = ax.bar(xx + (k - .5) * bw, h, bw * 0.92, color=col, label=lab)
        for bx, hv, (a, b) in zip(bars, h, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, hv + 2, f"{a}/{b}", ha="center", va="bottom", fontsize=5.3)
    ax.set_xticks(xx); ax.set_xticklabels(["γ 0.90→0.95", "γ 0.90→0.99"]); ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("learners that stop (%)", labelpad=1)
    ax.set_title("(d) E5: raising the discount", pad=3)
    ax.legend(frameon=False, loc="upper center", handlelength=1.0, borderaxespad=0.0, ncol=2, columnspacing=0.8)
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.4); ax.set_axisbelow(True)
    print("E5 flips", flips, "controls", ctrls)
    fig.savefig(os.path.join(out, "fig_scaling.pdf"))
    fig.savefig(os.path.join(out, "fig_scaling.png"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/2026-12-03_hpc30")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig1(a.data, a.out)
    fig2(a.data, a.out)
