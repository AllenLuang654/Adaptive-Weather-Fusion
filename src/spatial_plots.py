"""Vector illustrations of the information set and fitted contrasts."""

import numpy as np
from matplotlib.patches import FancyBboxPatch

from plots import blue, dest, green, ink, plt, red
from spatial_report import labels
from summary import load


def diagram():
    f, ax = plt.subplots(figsize=(7.08, 2.27))
    f.subplots_adjust(0, 0, 1, 1)
    ax.axis("off")
    ax.set(xlim=(0, 100), ylim=(0, 32))

    def text(x, y, s, c=ink, size=7.4, bold=False, ha="center"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=c,
            ha=ha,
            va="center",
            weight="bold" if bold else "normal",
        )

    def arrow(x, y, u, v, c=ink):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=c,
                linewidth=0.85,
                shrinkA=1,
                shrinkB=1,
                mutation_scale=7,
            ),
        )

    def box(x, y, w, h, t, c):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.18,rounding_size=0.6",
                lw=0.7,
                edgecolor=c,
                facecolor=c + "0D",
            )
        )
        text(x + w / 2, y + h / 2, t, c, 7.1)

    text(0.4, 30, "a    Which errors are available?", ink, 8.6, True, "left")
    text(46, 30, "b    Joint prediction at each cell", ink, 8.6, True, "left")
    ax.plot([44, 44], [1, 31], lw=0.5, color="#c1cbd3")
    text(
        0.5,
        25,
        "Five-day forecast   /   five-day release delay",
        blue,
        7.4,
        False,
        "left",
    )
    arrow(1, 15, 43, 15)
    ax.plot([2, 23], [15, 15], lw=3, color=green, solid_capstyle="butt")
    for x in np.linspace(2, 23, 28):
        ax.plot([x, x], [14.5, 15.6], lw=0.5, color="white")
    text(12, 19, "28 eligible starts", green, 7.1, True)
    for i, (x, day, label) in enumerate(
        [
            (23, "Sep 21", "Issue  $s$"),
            (31.5, "Sep 26", "Valid  $s+h$"),
            (40, "Oct 1", "Release  $t$"),
        ]
    ):
        ax.scatter([x], [15], color=[green, blue, red][i], s=16, zorder=5)
        text(x, 11.8, day, ink, 7, True)
        text(x, 8.8, label, ink, 6.6)
    text(27.2, 18, "$h$", blue, 8)
    text(35.8, 18, r"$\delta$", red, 8)
    text(0.6, 2.7, r"Use outcome only if  $s+h+\delta\leq t$.", ink, 8, False, "left")
    box(46.5, 19, 15, 7, "Current forecasts\nand location", blue)
    box(46.5, 9, 15, 7, "Signed errors\nand local RMSE", green)
    box(65, 14, 14.8, 8, "Local features\n+ two scales", ink)
    arrow(61.7, 22.5, 64.8, 20)
    arrow(61.7, 12.5, 64.8, 16)
    box(84, 19, 15, 7, "Softmax\nweights  $w$", blue)
    box(84, 9, 15, 7, "Sigmoid\nfraction  $q$", green)
    arrow(80, 20, 83.7, 22.5)
    arrow(80, 16, 83.7, 12.5)
    text(72.5, 10.8, "16 tanh units", ink, 6.8)
    text(73, 3.7, r"$\hat y = \sum_m w_m f_m - q\,\bar e_p$", ink, 10)
    f.savefig(dest / "design.pdf")
    plt.close(f)


def contrasts():
    rows = load("spatial-ci.csv")
    which = [3, 4, 5, 7, 8, 9, 10, 11, 12]
    f, axs = plt.subplots(1, 2, figsize=(7.06, 2.73))
    f.subplots_adjust(left=0.206, right=0.988, bottom=0.205, top=0.81, wspace=0.14)
    for ax, v, unit in zip(axs, "TZ", [1000, 1]):
        sub = [r for r in rows if r["var"] == v]
        sel = [sub[k] for k in which]
        names = [
            labels.get(r["model"], r["model"])
            + " − "
            + labels.get(r["base"], r["base"])
            for r in sel
        ]
        y = np.arange(len(sel))[::-1]
        for j in y[::2]:
            ax.axhspan(j - 0.48, j + 0.48, color="#f1f5f7", lw=0)
        ax.axvline(0, color=ink, lw=0.75, ls="--")
        for offset, c, prefix, lab in [
            (0.125, blue, "", "Weather only"),
            (-0.125, red, "cross", "Weather and seeds"),
        ]:
            for i, (yy, r) in enumerate(zip(y, sel)):
                lo, hi, t = [
                    unit * float(r[k]) for k in [prefix + "lo", prefix + "hi", "diff"]
                ]
                ax.plot([lo, hi], [yy + offset] * 2, color=c, lw=1.1)
                ax.plot(
                    t, yy + offset, "o", ms=3.1, color=c, label=lab if i == 0 else None
                )
        ax.set_yticks(y, names if v == "T" else [""] * len(y))
        ax.set_ylim(-0.55, 8.55)
        ax.tick_params(axis="y", length=0, labelsize=7.1)
        ax.set_title(
            "a    Temperature  (mK)" if v == "T" else "b    Geopotential  (m² s⁻²)",
            loc="left",
            fontweight="bold",
            fontsize=8.4,
        )
        ax.set_xlabel("Day-five RMSE difference")
    f.legend(
        *axs[0].get_legend_handles_labels(),
        loc="upper center",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.59, 1.017),
    )
    f.savefig(dest / "ablation.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


if __name__ == "__main__":
    diagram()
    contrasts()
