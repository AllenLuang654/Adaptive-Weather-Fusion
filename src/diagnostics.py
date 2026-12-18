"""Location-specific errors on the fine grid and spread strata on the coarse grid."""

import numpy as np
import torch

from study import (
    OUT,
    apply,
    areas,
    features,
    gate,
    history,
    root,
    seeds,
    test,
    train,
    write,
)


def calculate(v):
    data = np.load(root / (v + ".npz"))
    lat, lon = data["lat"], data["lon"]
    a, g = areas(lat, lon)
    t = slice(test.start - int(data["first"]), test.stop - int(data["first"]))
    maps = dict(lat=lat, lon=lon)
    bins = []
    saved = np.load(OUT / (v + "-mse.npz"))
    for k, d in enumerate(data["days"]):
        b = data["data"][k].reshape(-1, len(a), 4)
        tag = ("T" if v == "F" else v) + str(d)
        scale = float(np.load(root / (tag + "base.npz"))["scale"])
        e = b[:, :, :3] - b[:, :, 3:]
        h = history(e / scale, d, 5)[t]
        f = b[t, :, :3]
        dev = (f - f.mean(-1, keepdims=True)) / scale
        if v != "F":
            spread = np.ptp(b[:, :, :3], axis=-1)
            cut = np.quantile(
                spread[train].ravel(),
                [0.2, 0.4, 0.6, 0.8],
                weights=np.tile(a, len(spread[train])).astype("f8"),
                method="inverted_cdf",
            )
            idx = np.digitize(spread[t], cut)
        for m in ["D", "DH5"]:
            x = features(dev, h, g, m)
            surface = []
            mean_weights = []
            for s, seed in enumerate(seeds):
                net = gate()
                net.load_state_dict(
                    torch.load(root / f"{tag}-{m}-{seed}.pt", weights_only=True)
                )
                w = apply(net, x)
                err2 = (e[t] * w).sum(-1) ** 2
                np.testing.assert_allclose(
                    (err2 * a).mean(1, dtype="f8"), saved[m + str(d)][s], rtol=1e-6
                )
                if v == "F":
                    surface.append(np.sqrt(err2.mean(0, dtype="f8")))
                    mean_weights.append(w.mean(0, dtype="f8"))
                else:
                    for j in range(5):
                        weight = a * (idx == j)
                        bins.append(
                            dict(
                                var=v,
                                day=d,
                                model=m,
                                seed=seed,
                                group=j + 1,
                                lower=0 if j == 0 else cut[j - 1],
                                upper="inf" if j == 4 else cut[j],
                                share=weight.mean(dtype="f8"),
                                rmse=np.sqrt(
                                    (err2 * weight).sum(dtype="f8")
                                    / weight.sum(dtype="f8")
                                ),
                            )
                        )
            if v == "F":
                maps[m + str(d)] = np.mean(surface, 0).reshape(len(lon), len(lat))
                maps["w" + m + str(d)] = np.mean(mean_weights, 0).reshape(
                    len(lon), len(lat), 3
                )
            del x
        print(v, d, "matched issue-level scores", flush=True)
    if v == "F":
        np.savez_compressed(OUT / "local.npz", **maps)
    else:
        write("spread-" + v + ".csv", bins)


if __name__ == "__main__":
    for v in "TZF":
        calculate(v)
