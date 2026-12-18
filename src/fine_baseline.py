"""Fine-grid Simplex and scalar correction, using the same validation centers."""

import numpy as np

from expand import split, trailing, tune
from study import areas, convex, root, write


def run():
    data = np.load(root / "fine5.npy", mmap_mode="r").reshape(702, -1, 4)
    e = data[:, :, :3] - data[:, :, 3:]
    arch = np.load(root / "F.npz")
    a, _ = areas(arch["lat"], arch["lon"])
    rng = np.random.default_rng(2421)
    idx = np.stack([rng.choice(len(a), 2048, replace=False) for _ in range(702)])
    logs = []
    for j in range(3):
        tr, va, te = split(j)
        c = convex(e[tr], a)
        base = (e * c).sum(-1)
        b = trailing(base, 5, 5)
        ids = (np.arange(va.start, va.stop)[:, None], idx[va])
        beta = tune(base[ids], -b[ids], a[idx[va]], slice(None))

        def loss(x):
            return (x**2 * a).mean(1, dtype="f8")[None]

        np.savez_compressed(
            root / f"fine-base-{j}.npz",
            BC=loss(base[te] - beta * b[te]),
            Simplex=loss(base[te]),
        )
        logs.append(dict(fold=j, beta=beta, graph=c[0], fuxi=c[1], pangu=c[2]))
    write("fine-base.csv", logs)


if __name__ == "__main__":
    run()
