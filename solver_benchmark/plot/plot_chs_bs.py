import ast
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MPLCONFIGDIR = ROOT / ".mplconfig"
XDG_CACHE_HOME = ROOT / ".cache"
MPLCONFIGDIR.mkdir(exist_ok=True)
XDG_CACHE_HOME.mkdir(exist_ok=True)

os.environ["MPLCONFIGDIR"] = str(MPLCONFIGDIR)
os.environ["XDG_CACHE_HOME"] = str(XDG_CACHE_HOME)
os.environ["PATH"] = "/Library/TeX/texbin:" + os.environ.get("PATH", "")

import matplotlib as mpl
import matplotlib.pyplot as plt
import mpltex
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

DATA_PATH = ROOT.parent / "chs_ts.csv"
OUTPUT_PATH = ROOT.parent / "chs_ts.svg"
plt.rcParams["pgf.texsystem"] = "pdflatex"
plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


def parse_array(value: str) -> np.ndarray:
    return np.asarray(ast.literal_eval(value), dtype=float)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[df["Status"] == "Success"].copy()
    return df


@mpltex.acs_decorator
def plot_chs_bs(save_path: Path = OUTPUT_PATH, show: bool = False) -> None:
    df = load_data()

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    # inset = inset_axes(ax, width="42%", height="42%", loc="lower left", borderpad=1.0)

    solver_labels = {
        "Bisection": "Bisection (gce)",
        "root(Order1)": "Order1 (gce)",
        "A42": "A42 (gce)",
        "Brent": "Brent (gce)",
        "BFGS": "BFGS (ge)",
        "LBFGS": "L-BFGS (ge)",
        "GradientDescent": "GD (ge)",
        "ConjugateGradient": "CG (ge)",
    }

    solver_order = [
        "Bisection",
        "root(Order1)",
        "A42",
        "Brent",
        "BFGS",
        "LBFGS",
        "GradientDescent",
        "ConjugateGradient",
    ]

    colors = [
        "#1f77b4",
        "#d62728",
        "#ff7f0e",
        "#2ca02c",
        "#9467bd",
        "#17becf",
        "#e377c2",
        "#7f7f7f",
    ]
    markers = ["o", "s", "^", "D", "P", "X", "v", "h"]
    linestyles = ["-", "-", "-", "-", "--", "--", "--", "--"]

    style_map = {
        solver: {
            "color": color,
            "marker": marker,
            "linestyle": linestyle,
            "linewidth": 1.4,
            "markersize": 4.0,
            "markeredgewidth": 0.7,
        }
        for solver, color, marker, linestyle in zip(solver_order, colors, markers, linestyles)
    }

    for solver in solver_order:
        row = df[df["Solver"] == solver]
        if row.empty:
            continue

        record = row.iloc[0]
        calls = parse_array(record["BlackboxCalls"])
        residuals = parse_array(record["Residuals"])
        label = solver_labels.get(solver, solver)
        style = style_map[solver]

        ax.plot(calls, residuals, label=label, **style)
        # inset.plot(calls, residuals, **style)

    ax.set_xlabel(r"$\Delta N_f$", fontsize=9)
    ax.set_ylabel(r"$\epsilon$", fontsize=9)
    ax.set_yscale("log")
    # ax.set_xlim(-0.3, 14.3)
    # ax.set_ylim(1.2e-9, 8.0e-2)
    # set x =0, 2, 4, ..., 20
    ax.set_xticks(range(0, 21, 2))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(
        loc="best",
        ncol=2,
        fontsize=6.6,
        frameon=False,
        handlelength=2.3,
        columnspacing=1.1,
    )
    ax.grid(False)

    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.14, top=0.98)
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    fig.savefig(save_path, dpi=600, bbox_inches="tight")


    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    plot_chs_bs()

