"""Regenerate all quantitative figures and LaTeX rows from validated tables."""

import matplotlib as mpl

from summary import load

mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

dest = Path("paper")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8a99a7",
        "axes.linewidth": 0.65,
        "text.color": "#162d44",
        "axes.labelcolor": "#162d44",
        "pdf.fonttype": 42,
        "legend.fontsize": 7.3,
        "lines.linewidth": 1.55,
        "lines.markersize": 4,
    }
)
ink, blue, green, red, gray = "#183550", "#3468af", "#00847c", "#c25528", "#637688"
names = [
    "GraphCast",
    "FuXi",
    "Pangu",
    "Mean",
    "Inverse",
    "Rolling",
    "Simplex",
    "Affine",
    "CNN",
    "Geo",
    "D",
    "H",
    "DH1",
    "DH5",
    "DH10",
    "Fixed1",
    "Fixed10",
]
S = {(r["var"], int(r["day"]), r["model"]): r for r in load("scores.csv")}
C = {
    (r["var"], int(r["day"]), r["method"], r["reference"], int(r["block_starts"])): r
    for r in load("contrasts.csv")
}
E = {(int(r["day"]), r["model"], r["side"]): r for r in load("tails.csv")}
days = [1, 3, 5, 7, 10]


def val(v, m, k="rmse", ds=days):
    return np.array([float(S[v, d, m][k]) for d in ds])


def plot():
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.12))
    for ax, v, tag in zip(
        axes[:2], ["T", "Z"], ["a   Temperature", "b   Geopotential"]
    ):
        for m, color, marker in zip(
            ["GraphCast", "FuXi", "Pangu", "DH5"],
            [blue, red, gray, green],
            ["o", "s", "^", "D"],
        ):
            ax.plot(
                days,
                100 * (val(v, m) / val(v, "Mean") - 1),
                marker=marker,
                label=m,
                c=color,
            )
        ax.axhline(0, c=ink, lw=0.65, ls="--")
        ax.set_title(tag, loc="left", weight="bold")
        ax.set_xticks(days)
        ax.grid(axis="y", alpha=0.23)
        ax.set_xlabel("Lead (days)")
    axes[0].set_ylabel("RMSE vs. mean (%)")
    ax = axes[2]
    for m, color, marker, k in zip(
        ["GraphCast", "FuXi", "Pangu"],
        [blue, red, gray],
        ["o", "s", "^"],
        ["graph", "fuxi", "pangu"],
    ):
        ax.plot(days, val("T", "DH5", k), c=color, marker=marker, label=m)
    ax.set_title("c   DH5 weights, T2m", loc="left", weight="bold")
    ax.set_ylim(0, 0.85)
    ax.set_xticks(days)
    ax.set_xlabel("Lead (days)")
    ax.grid(axis="y", alpha=0.23)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.025),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1), pad=0.45, w_pad=1.15)
    fig.savefig(dest / "rank.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.13))
    for ax, v, tag in zip(
        axes, ["T", "Z", "F"], ["a   T2m, 5.625°", "b   Z500, 5.625°", "c   T2m, 1.5°"]
    ):
        ds = [1, 5, 10] if v == "F" else days
        for i, (metric, color, mark) in enumerate(
            [("D", green, "o"), ("Simplex", blue, "s")]
        ):
            ref = val(v, metric, ds=ds)
            y, lo, hi = [
                100 * np.array([float(C[v, d, "DH5", metric, 14][k]) for d in ds]) / ref
                for k in ("diff", "lo", "hi")
            ]
            ax.errorbar(
                np.array(ds) + (-0.15 if i == 0 else 0.15),
                y,
                yerr=[y - lo, hi - y],
                c=color,
                fmt=mark,
                capsize=2,
                lw=1.1,
                label="DH5 minus " + metric,
            )
        ax.set_title(tag, loc="left", weight="bold")
        ax.set_xticks(ds)
        ax.axhline(0, c=ink, lw=0.75, ls="--")
        ax.set_xlabel("Lead (days)")
        ax.grid(axis="y", alpha=0.23)
    axes[0].set_ylabel("RMSE change (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1), pad=0.45, w_pad=0.9)
    fig.savefig(dest / "history.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


if __name__ == "__main__":
    plot()
