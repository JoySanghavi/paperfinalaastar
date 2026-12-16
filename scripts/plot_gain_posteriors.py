"""
Gain posterior figures of notebooks/plot_posteriors.ipynb for several runs, without opening the notebook.

Runs the notebook's own setup cell and its two gain-figure cells ("# 1D gain marginals" and
"# Gain posterior vs truth") once per run, so the plotting code lives only in the notebook.
The figures are written as

    output/<run>/posterior_1d_gains_script_generated.{pdf,png}
    output/<run>/posterior_gains_vs_truth_script_generated.{pdf,png}

so the notebook's own posterior_1d_gains.pdf / posterior_gains_vs_truth.pdf are never overwritten.

Usage:  python scripts/plot_gain_posteriors.py [run_06 run_07 ...]     (default: run_06 … run_10)
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "plot_posteriors.ipynb"
OUT_SUFFIX = "_script_generated"
DEFAULT_RUNS = ["run_06", "run_07", "run_08", "run_09", "run_10"]

# First line of each notebook cell to run, in order
CELL_MARKERS = [
    "import numpy as np",              # setup: samples, gain format, truth, prior label, axis ranges
    "# 1D gain marginals",             # posterior_1d_gains
    "# Gain posterior vs truth",       # posterior_gains_vs_truth
]


def notebook_cells():
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
             if c["cell_type"] == "code"]
    out = []
    for marker in CELL_MARKERS:
        match = [src for src in cells if src.startswith(marker)]
        assert len(match) == 1, f"{NOTEBOOK.name}: {len(match)} code cells start with {marker!r}"
        out.append((marker, match[0]))
    return out


def main(runs):
    cells = notebook_cells()
    os.chdir(NOTEBOOK.parent)              # the setup cell finds the project root from the cwd
    for run in runs:
        print(f"\n{'=' * 30} {run} {'=' * 30}")
        ns = {"__name__": "__main__", "RUN_NAME": run, "OUT_SUFFIX": OUT_SUFFIX}
        for marker, src in cells:
            exec(compile(src, f"{NOTEBOOK.name} [{marker}]", "exec"), ns)
        plt.close("all")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_RUNS)
