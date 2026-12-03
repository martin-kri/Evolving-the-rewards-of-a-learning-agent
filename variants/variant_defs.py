"""Search-space variants: the same experiment with different gene ranges.

A variant only changes the gene ranges (the real value of each normalised gene). The
genome, the fitness, the algorithms, the budget and the MAP-Elites axes stay the same, so a
variant can be compared with the default experiment.

The ranges of a variant (bounds_of()) are passed to evolve.evaluate() / evolve.decode() as
the `bounds` argument and stored in every run file; the scripts that read run files decode
with the stored ranges (evolve.decode_run()). Nothing is changed globally, so the worker
processes need no special set-up on Windows or Linux.

To try another range, add one line to VARIANTS and use its name with --variant.
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository folder
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import evolve  # noqa: E402

DEFAULT_BOUNDS = dict(evolve.DEFAULT_BOUNDS)        # a plain copy (the values are tuples)
REWARD_GENES = ("trap", "wall", "step", "progress")   # "delay" is never widened, see below


def widened(factor, genes=REWARD_GENES):
    """Default range of each listed gene multiplied by `factor` (the 0 end stays at 0)."""
    return {g: tuple(v * factor for v in DEFAULT_BOUNDS[g]) for g in genes}


# name -> the genes whose range differs from the default
VARIANTS = {
    # the experiment as it is in evolve.py: trap -20..0, wall -5..0, step -1..0, progress 0..1
    "default": {},

    # every reward gene 2x / 4x wider: trap -40 / -80, wall -10 / -20, step -2 / -4, progress 2 / 4
    "wide_x2": widened(2),
    "wide_x4": widened(4),

    # only the progress reward wider (the gene where the DE winners sat at the edge)
    "wide_progress": {"progress": (0.0, 3.0)},

    # no progress reward at all: the gene is switched off (range 0..0), so evolution has to
    # find a scheme made of goal, trap, wall, step and delay only
    "no_progress": {"progress": (0.0, 0.0)},
}
# The delay gene keeps its range in every variant: MAX_DELAY is also the size of the delay
# axis of the MAP-Elites map, so changing it would change the map and break the comparison.


def bounds_of(name):
    if name not in VARIANTS:
        raise SystemExit(f"unknown variant '{name}'. Choose one of: {', '.join(VARIANTS)}")
    b = dict(DEFAULT_BOUNDS)
    b.update(VARIANTS[name])
    return b


def results_dir(name):
    return os.path.join(ROOT, "results", "variants", name)


def load_runs(folder):
    """All run files (*.json) of one results folder, e.g. results/variants/wide_x2."""
    evo = os.path.join(folder, "evolution")
    if not os.path.isdir(evo):
        evo = folder
    runs = []
    for path in sorted(glob.glob(os.path.join(evo, "*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def bounds_of_runs(runs):
    """The gene ranges the runs were evolved with (default if the file does not say).
    Stops if the folder mixes runs with different ranges."""
    found = {}
    for r in runs:
        b = {g: tuple(v) for g, v in evolve.bounds_of_run(r).items()}
        found[json.dumps(b, sort_keys=True)] = b
    if len(found) > 1:
        raise SystemExit("the run files in this folder were evolved with different gene ranges; "
                         "keep one variant per folder")
    return next(iter(found.values())) if found else dict(DEFAULT_BOUNDS)


if __name__ == "__main__":
    for name in VARIANTS:
        print(f"{name:14s}", {g: tuple(v) for g, v in bounds_of(name).items()})
