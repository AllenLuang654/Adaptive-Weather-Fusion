"""Summary of paired spatial contrasts and training-set interventions."""

import numpy as np

from plots import blue, dest, green, ink, plt, red
from summary import load


def figure():
    ci = {(r["tag"], r["model"], r["reference"]): r for r in load("control-deltas.csv")}
    f, axs = plt.subplots(1, 2, figsize=(7.05, 2.33))
    f.subplots_adjust(top=0.81, bottom=0.18, left=0.207, right=0.985, wspace=0.15)
    for ax, v in zip(axs, "TZ"):
        tags = [v + "1", v + "3", v + "5", v + "5", "F5", "F5"]
        for y in [0, 2, 4]:
            ax.axhspan(y - 0.45, y + 0.45, color="#eef3f7", lw=0)
        ax.axvline(0, color=ink, lw=0.7, ls="--")
        for idx, t in enumerate(tags):
            y = 5 - idx
            if v == "Z" and y < 2:
                ax.text(
                    0.38,
                    y,
                    "Temperature only",
                    color="#798a98",
                    fontsize=7,
                    va="center",
                    transform=ax.get_yaxis_transform(),
                )
                continue
            suffix = "Reg" if idx in (3, 5) else ""
            row = ci[t, "Space" + suffix, "Joint" + suffix]
            p, lo, hi = [
                float(row[k]) * (1000 if v == "T" else 1)
                for k in ("pooled", "lo", "hi")
            ]
            c = green if suffix else blue
            ax.plot([lo, hi], [y, y], color=c, lw=1.3)
            ax.scatter([p], [y], marker="D" if suffix else "o", s=19, color=c, zorder=4)
        ax.set_yticks(
            range(5, -1, -1),
            [
                "Coarse   /   day 1",
                "Coarse   /   day 3",
                "Coarse   /   day 5",
                "Coarse   /   day 5 Reg",
                "Fine   /   day 5",
                "Fine   /   day 5 Reg",
            ]
            if v == "T"
            else [""] * 6,
        )
        ax.tick_params(axis="y", length=0, labelsize=7)
        ax.set_ylim(-0.58, 5.55)
        ax.set_title(
            "a    Temperature  (mK)" if v == "T" else "b    Geopotential  (m² s⁻²)",
            loc="left",
            fontweight="bold",
            fontsize=8.5,
        )
        ax.set_xlabel("Spatial minus local RMSE")
    f.text(
        0.58, 0.95, "Lower favors spatial features", ha="center", fontsize=8, color=ink
    )
    f.savefig(dest / "scales.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(f)


def fits():
    data = load("control-diagnostics.csv")
    f, axes = plt.subplots(1, 2, figsize=(6.9, 2.28))
    f.subplots_adjust(left=0.09, right=0.985, bottom=0.2, top=0.77, wspace=0.35)
    for ax, v in zip(axes, "TZ"):

        def val(m, k):
            return np.array(
                [float(r[k]) for r in data if r["var"] == v and r["model"] == m]
            )

        for i, (k, lab, c) in enumerate(
            [
                ("train", "Training probe", blue),
                ("valid", "Validation", green),
                ("test", "Test", red),
            ]
        ):
            diff = (val("Space", k) - val("Joint", k)) * (1000 if v == "T" else 1)
            ax.bar(np.arange(3) + (i - 1) * 0.23, diff, width=0.21, label=lab, color=c)
        ax.axhline(0, color=ink, lw=0.65)
        ax.set_ylabel("RMSE gap (mK)" if v == "T" else "RMSE gap (m² s⁻²)")
        ax.set_title(
            "a    Temperature" if v == "T" else "b    Geopotential",
            loc="left",
            fontweight="bold",
            fontsize=8,
        )
        ax.set_xticks(range(3), ["Jun–Jul", "Aug–Sep", "Oct–Dec 16"])
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.54, 1.02),
    )
    f.savefig(dest / "gaps.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(f)


if __name__ == "__main__":
    figure()
    fits()
