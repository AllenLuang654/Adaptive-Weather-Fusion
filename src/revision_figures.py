"""Rebuild extended analyses from the released evaluation arrays."""

import json
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from expand import delays, windows
from plots import E, blue, days, dest, gray, green, ink, plt, red
from study import OUT, areas, write
from summary import load
from tables import table

two = LinearSegmentedColormap.from_list(
    "two", ["#024952", "#15958d", "#9ed6c9", "#f8f8f4", "#f7c99d", "#de7844", "#97342b"]
)
purple = "#79518E"
c = {
    (r["var"], int(r["day"]), int(r["fold"]), r["method"], r["reference"]): r
    for r in load("forward-ci.csv")
    if r["block"] == "14"
}
sc = {
    (r["var"], int(r["day"]), int(r["fold"]), r["model"]): float(r["rmse"])
    for r in load("forward-scores.csv")
}
fx = {
    (r["var"], int(r["day"]), int(r["window"]), int(r["delay"])): float(r["pct"])
    for r in load("factorial-scores.csv")
}


def save(fig, name):
    fig.savefig(dest / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def finish(ax, title):
    ax.axhline(0, ls="--", color=ink, linewidth=0.75, zorder=1)
    ax.grid(axis="y", alpha=0.18)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_axisbelow(True)


def paired():
    fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.63))
    labs = ["Jun–Jul", "Aug–Sep", "Oct–Dec 16", "Pooled (simultaneous)"]
    for ax, v, tag in zip(
        axes, "TZ", ["a   2 m temperature", "b   500 hPa geopotential"]
    ):
        for k, (color, m) in enumerate(
            zip([blue, red, purple, green], ["o", "^", "s", "D"])
        ):
            sel = [c[v, d, k, "DH5", "D"] for d in days]
            keys = ["diff", "simlo", "simhi"] if k == 3 else ["diff", "lo", "hi"]
            y, lower, h = [
                np.array([float(r[key]) for r in sel]) * (1000 if v == "T" else 1)
                for key in keys
            ]
            ax.errorbar(
                np.arange(5) + 0.165 * (k - 1.5),
                y,
                yerr=[y - lower, h - y],
                fmt=m,
                lw=1.5 if k == 3 else 0.88,
                capsize=1.7,
                ms=4.3 if k == 3 else 3.3,
                c=color,
                label=labs[k],
            )
        finish(ax, tag)
        ax.set_ylabel("DH5 − D (mK)" if v == "T" else "DH5 − D (m² s⁻²)")
        ax.set_xticks(range(5), days)
        ax.set_xlabel("Lead (days)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.016),
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1), pad=0.45, w_pad=1)
    save(fig, "periods")


def trace():
    fig, ax = plt.subplots(figsize=(7.04, 2.28))
    raw = np.load(OUT / "forward.npz")

    def curve(name):
        mse = raw["T_5_" + name]
        return np.sqrt(mse.reshape(len(mse), 199, 2).mean(-1)).mean(0) * 1000

    y = curve("DH5") - curve("D")
    xx = np.arange(len(y))
    ax.bar(xx, y, color=np.where(y < 0, "#a8d6cd", "#f2b481"), width=0.95, lw=0)
    for start, end in [(0, 61), (61, 122), (122, 199)]:
        sm = np.convolve(y[start:end], np.ones(7) / 7, "valid")
        ax.plot(xx[start + 3 : end - 3], sm, c=ink, lw=1.6)
    for i in [60.5, 121.5]:
        ax.axvline(i, lw=0.85, ls=":", color=gray)
    ax.set_xlim(-1, 199)
    ax.axhline(0, c=gray, lw=0.65)
    ax.set_ylabel("Daily RMSE change (mK)")
    ax.set_xticks(
        [0, 30, 61, 92, 122, 153, 183],
        ["Jun 1", "Jul 1", "Aug 1", "Sep 1", "Oct 1", "Nov 1", "Dec 1"],
    )
    ax.set_title("Day 5 temperature   /   DH5 minus D", loc="left", weight="bold")
    ax.set_title(
        f"Lower error on {(y < 0).sum()} of 199 days", loc="right", color=green
    )
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(pad=0.36)
    save(fig, "daily")
    write(
        "daily.csv",
        [
            dict(date=str(np.datetime64("2020-06-01") + int(j)), dh5_minus_d_mK=delta)
            for j, delta in enumerate(y)
        ],
    )
    print("daily", sum(y < 0), y.min(), y.max())


def spatial():
    coast = json.loads(Path("assets/ne_110m_coastline.geojson").read_text())
    lines = [f["geometry"]["coordinates"] for f in coast["features"]]
    archive = np.load(OUT / "local.npz")
    a, _ = areas(archive["lat"], archive["lon"])
    fig, ax = plt.subplots(2, 2, figsize=(7.07, 4.40))
    warm = LinearSegmentedColormap.from_list(
        "warm", ["#ecf4e9", "#89c9bf", "#3686a4", "#355d91", "#2b214a"]
    )
    X = np.arange(241) * 1.5 - 180.75
    Y = np.r_[-90, np.arange(120) * 1.5 - 89.25, 90]
    info = []
    for j, d in enumerate([1, 5, 10]):
        err = 1000 * (archive["DH5" + str(d)] - archive["D" + str(d)])
        frac = (a * (err.ravel() < 0)).mean(dtype="f8")
        info.append(dict(day=d, area_lower=frac))
    for j, (cell, data, title) in enumerate(
        zip(
            ax.flat,
            [archive["D5"]]
            + [
                1000 * (archive["DH5" + str(d)] - archive["D" + str(d)])
                for d in [1, 5, 10]
            ],
            [
                "a   Day 5  /  D error (K)",
                "b   Day 1  /  DH5 − D (mK)",
                "c   Day 5  /  DH5 − D (mK)",
                "d   Day 10  /  DH5 − D (mK)",
            ],
        )
    ):
        f = np.roll(data, 120, axis=0).T
        p = cell.pcolormesh(
            X,
            Y,
            f,
            cmap=warm if j == 0 else two,
            vmin=0 if j == 0 else -30,
            vmax=2.5 if j == 0 else 30,
            rasterized=True,
        )
        cell.add_collection(
            LineCollection(lines, colors="#172e46", lw=0.28, alpha=0.88)
        )
        cell.set_xlim(-180, 179.25)
        cell.set_ylim(-90, 90)
        cell.set_title(title, weight="bold", loc="left", fontsize=8.2, pad=4)
        if j:
            cell.set_title(
                f"{info[j - 1]['area_lower']:.1%} of area",
                loc="right",
                color=green,
                fontsize=7.5,
                pad=4,
            )
        cell.set_yticks([-60, 0, 60], ["60°S", "0°", "60°N"] if j % 2 == 0 else [])
        cell.set_xticks(
            [-120, -60, 0, 60, 120],
            ["120°W", "60°W", "0°", "60°E", "120°E"] if j >= 2 else [],
        )
        cell.tick_params(axis="both", labelsize=6.4, length=2, pad=2)
        for sp in cell.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.3)
        if j == 0:
            p0 = p
    fig.subplots_adjust(
        left=0.053, right=0.995, top=0.95, bottom=0.178, hspace=0.24, wspace=0.065
    )
    for im, pos, title, ticks, ext in [
        (p0, 0.063, "Local RMSE (K)", [0, 0.5, 1, 1.5, 2, 2.5], "max"),
        (p, 0.55, "Change in local RMSE (mK)", [-30, -15, 0, 15, 30], "both"),
    ]:
        cb = fig.colorbar(
            im,
            cax=fig.add_axes([pos, 0.078, 0.414, 0.022]),
            orientation="horizontal",
            ticks=ticks,
            extend=ext,
        )
        cb.ax.tick_params(labelsize=6.6, length=2, pad=1)
        cb.set_label(title, fontsize=7, labelpad=1.2)
        cb.outline.set_visible(False)
    fig.savefig(dest / "local.pdf", bbox_inches="tight", pad_inches=0.035, dpi=360)
    plt.close(fig)
    write("area.csv", info)


def matrix():
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.32))
    for i, v in enumerate("TZ"):
        for j, d in enumerate([1, 5, 10]):
            ax = axes[i, j]
            arr = np.array(
                [[fx[v, d, w, lag_days] for lag_days in delays] for w in windows]
            )
            lim = 1 if i == 0 else 0.25
            ax.imshow(arr, cmap=two, vmin=-lim, vmax=lim, aspect="auto")
            for (r, col), x in np.ndenumerate(arr):
                label = f"{x:+.2f}" if abs(x) >= 0.005 else "0.00"
                ax.text(
                    col,
                    r,
                    label,
                    ha="center",
                    va="center",
                    fontsize=7.1,
                    color="white" if abs(x) > 0.62 * lim else ink,
                )
            ax.set_title(
                f"{'abcdef'[i * 3 + j]}   {'T2m' if i == 0 else 'Z500'}   /   Day {d}",
                weight="bold",
                loc="left",
                fontsize=8,
                pad=4,
            )
            ax.set_yticks(range(4), windows if j == 0 else [])
            ax.set_xticks(range(4), delays if i == 1 else [])
            if j == 0:
                ax.set_ylabel("Window (days)")
            if i == 1:
                ax.set_xlabel("Delay (days)")
            ax.tick_params(length=0, pad=3)
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.tight_layout(pad=0.4, h_pad=0.65, w_pad=0.85)
    save(fig, "window")


def conditions():
    fig, axes = plt.subplots(1, 3, figsize=(7.04, 2.27))
    rows = []
    for j, v in enumerate("TZ"):
        raw = load("spread-" + v + ".csv")
        for d, color, marker in zip([1, 5, 10], [green, blue, red], ["o", "s", "^"]):
            arr = [r for r in raw if int(r["day"]) == d]
            scores = np.array([float(r["rmse"]) for r in arr]).reshape(2, 3, 5).mean(1)
            y = 100 * (scores[1] / scores[0] - 1)
            for q in range(5):
                rows.append(dict(var=v, day=d, group=q + 1, change_pct=y[q]))
            axes[j].plot(range(1, 6), y, marker=marker, c=color, label="Day " + str(d))
        axes[j].set_xticks(range(1, 6))
        axes[j].set_xlabel("Range quintile (low to high)")
        finish(axes[j], ["a   T2m", "b   Z500"][j])
    write("quintiles.csv", rows)
    axes[0].set_ylabel("RMSE change (%)")
    for side, col, mk in [("hot", red, "o"), ("cold", blue, "s")]:
        y = [
            100 * (float(E[d, "DH5", side]["csi"]) - float(E[d, "D", side]["csi"]))
            for d in days
        ]
        axes[2].bar(
            np.arange(5) + (0.17 if side == "hot" else -0.17),
            y,
            0.33,
            color=col,
            label=side.title(),
        )
    axes[2].set_ylabel("CSI change (points)")
    axes[2].set_xticks(range(5), days)
    axes[2].set_xlabel("Lead (days)")
    finish(axes[2], "c   T2m thresholds")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.32, -0.019),
        frameon=False,
    )
    fig.legend(
        *axes[2].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.86, -0.019),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.087, 1, 1), pad=0.44, w_pad=1.1)
    save(fig, "conditions")


def correction():
    fig, axes = plt.subplots(1, 2, figsize=(7.03, 2.30))
    for ax, v, tag in zip(axes, "TZ", ["a   Temperature", "b   Geopotential"]):
        for j, (label, x, y, col, mk) in enumerate(
            [
                ("DH5 − D", "DH5", "D", blue, "o"),
                ("BC − Simplex", "Debias", "Simplex", red, "s"),
                ("DH5+BC − D+BC", "DH5BC", "DBC", green, "D"),
            ]
        ):
            arr = [c[v, d, 3, x, y] for d in days]
            factor = 1000 if v == "T" else 1
            pt, lo, hi = [
                factor * np.array([float(r[z]) for r in arr])
                for z in ["diff", "lo", "hi"]
            ]
            ax.errorbar(
                np.arange(5) + 0.18 * (j - 1),
                pt,
                yerr=[pt - lo, hi - pt],
                fmt=mk,
                lw=1.05,
                capsize=2,
                c=col,
                label=label,
            )
        ax.set_xticks(range(5), days)
        ax.set_xlabel("Lead (days)")
        ax.set_ylabel("RMSE change (mK)" if v == "T" else "RMSE change (m² s⁻²)")
        finish(ax, tag)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.012),
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1), pad=0.45, w_pad=1)
    save(fig, "correction")


def rows():
    labels = {"Debias": "BC", "DH5BC": "DH5+BC", "DBC": "D+BC"}
    methods = [
        "Mean",
        "Simplex",
        "Rolling",
        "Shrink",
        "D",
        "Shift",
        "DH5",
        "Debias",
        "DBC",
        "DH5BC",
    ]
    lines = []
    for m in methods:
        if m in ["D", "Debias"]:
            lines.append(r"\midrule")
        lines.append(
            [labels.get(m, m)]
            + [
                format(sc[v, d, 3, m], ".5f" if v == "T" else ".2f")
                for v in "TZ"
                for d in days
            ]
        )
    table("pooledrows", lines)
    lines = []
    for v in "TZ":
        if v == "Z":
            lines.append(r"\midrule")
        for d in days:
            row = [v, str(d)]
            for m, b in [("DH5", "D"), ("DH5", "Shift"), ("DH5BC", "DBC")]:
                r = c[v, d, 3, m, b]
                keys = ["diff", "simlo", "simhi"] if b == "D" else ["diff", "lo", "hi"]
                pt, lo, hi = [float(r[k]) * (1000 if v == "T" else 1) for k in keys]
                row.extend([f"${pt:.3f}$", f"$[{lo:.3f}, {hi:.3f}]$"])
            lines.append(row)
    table("jointrows", lines)
    for v in "TZ":
        lines = []
        for w in windows:
            if w != 3:
                lines.append(r"\midrule")
            for lag in delays:
                lines.append(
                    [str(w), str(lag)] + [f"{fx[v, d, w, lag]:+.3f}" for d in days]
                )
        table("window" + v, lines)
    lines = []
    for v in "TZ":
        for j in range(3):
            if lines:
                lines.append(r"\midrule")
            for m in ["Simplex", "D", "Shift", "DH5", "Debias", "DBC", "DH5BC"]:
                lines.append(
                    [v, ["Jun--Jul", "Aug--Sep", "Oct--Dec"][j], labels.get(m, m)]
                    + [
                        format(sc[v, d, j, m], ".5f" if v == "T" else ".3f")
                        for d in days
                    ]
                )
    table("periodrows", lines)


if __name__ == "__main__":
    paired()
    trace()
    spatial()
    matrix()
    conditions()
    correction()
    rows()
