"""Exploratory stratification of the two matched gates by latitude."""

import sys

from plots import dest, plt
from study import (
    apply,
    areas,
    features,
    gate,
    history,
    np,
    root,
    seeds,
    test,
    torch,
    write,
)
from summary import load


def calculate():
    rows = []
    for v in "TZ":
        z = np.load(root / (v + ".npz"))
        data = z["data"]
        lat = z["lat"]
        a, g = areas(lat, z["lon"])
        ix = np.tile(np.floor((lat + 90) / 30).astype(int), len(z["lon"]))
        for k, d in enumerate(z["days"]):
            tag = v + str(d)
            base = np.load(root / (tag + "base.npz"))
            b = data[k].reshape(len(data[k]), -1, 4)
            scale = float(base["scale"])
            f = b[:, :, :3]
            e = f - b[:, :, 3:]
            dev = (f - f.mean(-1, keepdims=True)) / scale
            h = history(e / scale, d, 5)
            for name in ["D", "DH5"]:
                x = features(dev[test], h[test], g, name)
                for seed in seeds:
                    net = gate()
                    net.load_state_dict(
                        torch.load(root / f"{tag}-{name}-{seed}.pt", weights_only=True)
                    )
                    err = (apply(net, x) * e[test]).sum(-1) ** 2
                    for j in range(6):
                        m = ix == j
                        r = np.sqrt(
                            np.average(err[:, m].mean(0, dtype="f8"), weights=a[m])
                        )
                        rows.append(
                            dict(
                                var=v,
                                day=d,
                                model=name,
                                seed=seed,
                                south=30 * j - 90,
                                rmse=r,
                            )
                        )
    write("latitude.csv", rows)


def plot_bands():
    rows = load("latitude.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.14))
    for ax, v, title in zip(axes, "TZ", ["a   Temperature", "b   Geopotential"]):

        def mat(name):
            r = [x for x in rows if x["var"] == v and x["model"] == name]
            return (
                np.array([float(x["rmse"]) for x in r]).reshape(5, 3, 6).mean(1).T[::-1]
            )

        diff = 100 * (mat("DH5") / mat("D") - 1)
        print(v, np.round(diff, 3))
        from matplotlib.colors import LinearSegmentedColormap

        cm = LinearSegmentedColormap.from_list(
            "diff", ["#006960", "#f5f6f6", "#bb4821"]
        )
        ax.imshow(diff, cmap=cm, vmin=-1.6, vmax=1.6, aspect="auto")
        for (j, k), x in np.ndenumerate(diff):
            ax.text(
                k,
                j,
                format(x, "+.2f"),
                ha="center",
                va="center",
                fontsize=7.0,
                color="white" if abs(x) > 1.05 else "#11283d",
            )
        ax.set_xticks(range(5), ["1", "3", "5", "7", "10"])
        ax.set_yticks(
            range(6), ["60–90°N", "30–60°N", "0–30°N", "0–30°S", "30–60°S", "60–90°S"]
        )
        ax.set_xlabel("Lead (days)")
        ax.set_title(title, weight="bold", loc="left")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(pad=0.35, w_pad=1.15)
    fig.savefig(dest / "latitude.pdf", bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    if "calculate" in sys.argv:
        calculate()
    plot_bands()
