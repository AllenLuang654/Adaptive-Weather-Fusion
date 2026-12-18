"""Frozen bias transfer, edge contrasts and corrected threshold-event metrics."""

import numpy as np
import torch

from expand import trailing
from study import (
    OUT,
    apply,
    areas,
    events,
    features,
    gate,
    history,
    root,
    seeds,
    test,
    write,
)
from summary import load


def edges(x, a, nlon, nlat):
    x = x.reshape(len(x), nlon, nlat).astype("f8")
    w = a.reshape(nlon, nlat)
    b = (w[:, :-1] + w[:, 1:]) / 2
    z = (np.roll(x, -1, axis=1) - x) ** 2
    m = np.diff(x, axis=2) ** 2
    return np.sqrt(((z * w).sum() + (m * b).sum()) / (len(x) * (w.sum() + b.sum())))


def compute(v, rows, counts):
    pack = np.load(root / (v + ".npz"))
    a, g = areas(pack["lat"], pack["lon"])
    start = int(pack["first"])
    te = slice(test.start - start, test.stop - start)
    coef = {
        int(r["day"]): float(r["beta"])
        for r in load("coefficients.csv")
        if r["var"] == "T" and r["fold"] == "2"
    }
    raw = np.load(OUT / (v + "-mse.npz"))
    forward = np.load(OUT / "forward.npz")
    losses = {}
    for k, b in enumerate(pack["data"]):
        d = int(pack["days"][k])
        tag = f"T{d}"
        ref = np.load(root / (tag + "base.npz"))
        c, scale = ref["cw"], float(ref["scale"])
        b = b.reshape(len(b), -1, 4)
        e = b[:, :, :3] - b[:, :, 3:]
        simplex = (e * c).sum(-1)
        bc = coef[d] * trailing(simplex, d, 5)[te]
        y = b[te, :, 3]
        f = b[te, :, :3]
        h = history(e / scale, d, 5)[te]
        dev = (f - f.mean(-1, keepdims=True)) / scale
        x = features(dev, h, g, "DH5")

        def rms(z):
            return edges(z, a, len(pack["lon"]), len(pack["lat"]))

        truth = rms(y)

        def collect(name, err, seed=0):
            assert np.isfinite(err).all()
            mse = (err**2 * a).mean(1, dtype="f8")
            key = name + str(d)
            losses.setdefault(key, []).append(mse)
            rows.append(
                dict(
                    grid=v,
                    day=d,
                    model=name,
                    seed=seed,
                    rmse=np.sqrt(mse.mean()),
                    edge_ratio=rms(y + err) / truth,
                    edge_error=rms(err),
                    reference=truth,
                )
            )
            if v == "T" and name in ("BC", "DH5BC"):
                for side, threshold, op in zip(
                    ["cold", "hot"], events(d).transpose(1, 0, 2), [np.less, np.greater]
                ):
                    obs = op(y, threshold)
                    pred = op(y + err, threshold)
                    hit, miss, false = [
                        (a * mask).sum(dtype="f8")
                        for mask in (pred & obs, ~pred & obs, pred & ~obs)
                    ]
                    counts.append(
                        dict(
                            day=d,
                            model=name,
                            seed=seed,
                            side=side,
                            csi=hit / (hit + miss + false),
                            pod=hit / (hit + miss),
                            far=false / (hit + false),
                            conditional_rmse=np.sqrt(
                                (err**2 * a * obs).sum(dtype="f8") / (hit + miss)
                            ),
                        )
                    )

        collect("Simplex", simplex[te])
        collect("BC", simplex[te] - bc)
        for seed in seeds:
            net = gate()
            net.load_state_dict(
                torch.load(root / f"{tag}-DH5-{seed}.pt", weights_only=True)
            )
            err = (apply(net, x) * e[te]).sum(-1)
            collect("DH5", err, seed)
            collect("DH5BC", err - bc, seed)
        for name in ("Simplex", "DH5", "BC", "DH5BC"):
            key = name + str(d)
            if key in raw.files:
                np.testing.assert_allclose(losses[key], raw[key], rtol=1e-6)
            if v == "T":
                m = "Debias" if name == "BC" else name
                np.testing.assert_allclose(
                    losses[key], forward[f"T_{d}_{m}"][:, -154:], rtol=1e-6
                )
        print("checked", v, d, flush=True)
    np.savez_compressed(OUT / f"edges-{v}.npz", **losses)


if __name__ == "__main__":
    rows, counts = [], []
    for v in "TF":
        compute(v, rows, counts)
    write("edge-scores.csv", rows)
    write("corrected-events.csv", counts)
