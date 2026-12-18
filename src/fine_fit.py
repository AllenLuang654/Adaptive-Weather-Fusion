"""Day-five direct fitting on fine-grid inputs. Keep the number of centers matched."""

import numpy as np
import torch

from controls import SEEDS, Control, persist
from expand import split
from study import areas, convex, features, fit, root


def stencil(ids, nx=240, ny=121):
    x, y = ids // ny, ids % ny
    grid = []
    for radius in (1, 2):
        ring = []
        for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            i, j = x + radius * di, y + radius * dj
            i = i + (nx // 2) * ((j < 0) | (j >= ny))
            j = np.where(j < 0, -j, np.where(j >= ny, 2 * (ny - 1) - j, j))
            ring.append((i % nx) * ny + j)
        grid.append(ring)
    return grid


def build_x(loc, ids):
    def sample(idx):
        return loc[np.arange(len(loc))[:, None], idx, 3:12]

    center = loc[np.arange(len(loc))[:, None], ids]
    x = np.zeros((*center.shape[:2], 69), dtype="f4")
    x[:, :, :12] = center
    for r, ring in enumerate(stencil(ids)):
        E, W, N, S = map(sample, ring)
        x[:, :, 15 + 27 * r : 42 + 27 * r] = np.concatenate(
            [(E - W) / 2, (N - S) / 2, (E + W + N + S) / 4 - center[:, :, 3:]], -1
        )
    return x


def run(j):
    tr, va, te = split(j)
    arch = np.load(root / "F.npz")
    a, g = areas(arch["lat"], arch["lon"])
    arr = np.load(root / "fine5.npy", mmap_mode="r").reshape(702, -1, 4)
    e = arr[: te.stop, :, :3] - arr[: te.stop, :, 3:]
    scale = float(
        np.sqrt((e[tr] ** 2 * a[None, :, None]).mean((0, 1), dtype="f8")).mean()
    )
    c = convex(e[tr], a)
    # Cache the 28 latest eligible signed means and RMS for each issue.
    means = np.empty((te.stop, len(a), 3), dtype="f4")
    rms = np.empty_like(means)
    for i in range(68, te.stop):
        history = e[i - 47 : i - 19]
        assert len(history) == 28
        means[i] = history.mean(0, dtype="f8")
        rms[i] = np.sqrt((history**2).mean(0, dtype="f8")) / scale

    def batch(sl, idx):
        f = arr[sl, :, :3]
        dev = (f - f.mean(-1, keepdims=True)) / scale
        loc = np.concatenate(
            [features(dev, rms[sl], g, "DH5"), (means[sl] / scale).clip(-6, 6)], -1
        )
        x = build_x(loc, idx)
        take = np.arange(len(x))[:, None], idx
        b = (means[sl][take] * c).sum(-1, keepdims=True)
        y = (np.concatenate([e[sl][take], b], -1) / scale).astype("f4")
        return x, y, a[idx]

    rng = np.random.default_rng(2421)
    idx = np.stack([rng.choice(len(a), 2048, replace=False) for _ in range(702)])
    X = np.empty((va.stop, 2048, 69), dtype="f4")
    Y = np.empty((va.stop, 2048, 4), dtype="f4")
    A = np.empty((va.stop, 2048), dtype="f4")
    for seg in (tr, va):
        for first in range(seg.start, seg.stop, 12):
            st = slice(first, min(first + 12, seg.stop))
            X[st], Y[st], A[st] = batch(st, idx[st])
    models = {}
    logs = []
    for m in ("Joint", "Space", "JointReg", "SpaceReg"):
        models[m] = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            net, step, score = fit(
                X, Y, A, seed, 500, tr, va, custom=Control(m), decay=m.endswith("Reg")
            )
            models[m].append(net)
            logs.append(
                dict(
                    var="F",
                    day=5,
                    fold=j,
                    model=m,
                    seed=seed,
                    step=step,
                    train="",
                    valid=np.sqrt(score) * scale,
                    var0="",
                    sat0="",
                    variance="",
                    sat="",
                    offset="",
                )
            )
        print("Fit fine", j, m, flush=True)
    del X, Y, A
    data = {m: [] for m in models}
    with torch.no_grad():
        for first in range(te.start, te.stop, 4):
            st = slice(first, min(first + 4, te.stop))
            x, y, w = batch(
                st, np.broadcast_to(np.arange(len(a)), (st.stop - first, len(a)))
            )
            for m, nets in models.items():
                mse = []
                for net in nets:
                    err = (net(torch.from_numpy(x)).numpy() * y).sum(-1) * scale
                    mse.append((err**2 * w).mean(1, dtype="f8"))
                data[m].append(np.array(mse))
    persist(f"F5-{j}", {m: np.concatenate(v, axis=1) for m, v in data.items()}, logs)
    print("Scored fine", j, flush=True)


if __name__ == "__main__":
    for j in range(3):
        run(j)
