"""Matched multiscale and signed-error ablations, day five."""

import sys

import numpy as np
import torch
from torch import nn

from expand import segment, split, standardize, trailing, tune
from study import OUT, apply, convex, features, fit, history, root, write

SEEDS = (11, 29, 47, 71, 97)
VARIANTS = ("Signed", "Joint", "Space", "Fast", "Unsigned", "Current", "Slow")


def neighbors(x, r):
    # Longitude-major order. Reflect cell centres across a pole with half a turn.
    z = x.reshape(len(x), 64, 32, -1)
    top = np.roll(z[:, :, -r:][:, :, ::-1], 32, axis=1)
    bot = np.roll(z[:, :, :r][:, :, ::-1], 32, axis=1)
    N = np.concatenate([z[:, :, r:], top], 2)
    S = np.concatenate([bot, z[:, :, :-r]], 2)
    W, E = np.roll(z, r, 1), np.roll(z, -r, 1)
    return np.concatenate(
        [(E - W) / 2, (N - S) / 2, (N + S + W + E) / 4 - z], -1
    ).reshape(len(x), 2048, -1)


def make_inputs(x, s, instant):
    out = np.empty((*x.shape[:-1], 69), dtype="f4")
    out[:, :, :9] = x
    out[:, :, 9:12] = s.clip(-6, 6)
    out[:, :, 12:15] = instant.clip(-6, 6)
    for i in range(0, len(x), 32):
        sl = slice(i, i + 32)
        for k, r in enumerate((1, 2)):
            out[sl, :, 15 + k * 27 : 42 + k * 27] = neighbors(out[sl, :, 3:12], r)
    return out


class Joint(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(69, 16), nn.Tanh(), nn.Linear(16, 4))
        mask = torch.ones(69)
        if mode not in ("Fast", "Slow"):
            mask[12:15] = 0
        if mode not in ("Space", "Fast", "Slow", "Current"):
            mask[15:] = 0
        if mode == "Unsigned":
            mask[9:12] = 0
        if mode == "Current":
            mask[15:].reshape(6, 9)[:, 3:] = 0
        self.register_buffer("mask", mask)
        self.correction = float(mode not in ("Signed", "Unsigned"))

    def forward(self, x):
        z = self.net(x * self.mask)
        return torch.cat(
            [z[..., :3].softmax(-1), -self.correction * z[..., 3:].sigmoid()], -1
        )


def run(v, j):
    tr, va, te = split(j)
    f, e, a, g, d = segment(v, 2)
    short_f, short, _, _, _ = segment(v, 0)
    dev, norm, scale = standardize(f, e, a, tr)
    shortscale = standardize(short_f, short, a, tr)[2]
    del short_f
    signed = trailing(norm, 5, 5)
    instant = trailing(short / shortscale, 1, 0, 1)
    base = convex(e[tr], a)
    b = trailing((e * base).sum(-1), 5, 5)
    beta = tune((e * base).sum(-1), -b, a, va)
    target = np.concatenate([norm, (b / scale)[..., None]], -1).astype("f4")
    h = history(norm, d, 5)
    data = {}
    logs = []
    original = np.load(OUT / "forward.npz")
    ids = slice(te.start - 304, te.stop - 304)

    def save(m, err):
        data.setdefault(m, []).append((err**2 * a).mean(1, dtype="f8"))

    save("BC", (e[te] * base).sum(-1) - beta * b[te])
    spatial_input = None
    for mode in ("D", "DH5", *VARIANTS):
        if mode in ("D", "DH5"):
            x = features(dev, h, g, mode)
        else:
            if spatial_input is None:
                spatial_input = make_inputs(features(dev, h, g, "DH5"), signed, instant)
            x = spatial_input
            if mode == "Slow":
                x[:, :, 12:15] = trailing(short / shortscale, 1, 5, 1).clip(-6, 6)
            else:
                x[:, :, 12:15] = instant.clip(-6, 6)
        assert (
            np.isfinite(x[tr]).all()
            and np.isfinite(x[va]).all()
            and np.isfinite(x[te]).all()
        )
        for seed in SEEDS:
            if mode in VARIANTS:
                torch.manual_seed(seed)
                model, step, score = fit(
                    x, target, a, seed, 500, tr, va, custom=Joint(mode)
                )
                pred = apply(model, x[te])
                err = (pred * target[te]).sum(-1) * scale
                save(mode, err)
            else:
                model, step, score = fit(x, norm, a, seed, 500, tr, va)
                pred = apply(model, x[te])
                err = (pred * e[te]).sum(-1)
                save(mode, err)
                save(mode + "BC", err - beta * b[te])
            logs.append(
                dict(
                    var=v,
                    fold=j,
                    model=mode,
                    seed=seed,
                    step=step,
                    val=np.sqrt(score) * scale,
                    correction=np.average(-pred[..., 3].mean(0), weights=a)
                    if mode in VARIANTS
                    else "",
                )
            )
        print(v, j, mode, np.sqrt(np.mean(data[mode], 1)).mean(), flush=True)
    for key in ("D", "DH5", "DBC", "DH5BC", "BC"):
        ref = "Debias" if key == "BC" else key
        np.testing.assert_allclose(
            data[key][:3], original[f"{v}_5_{ref}"][:, ids], rtol=3e-6
        )
    np.savez_compressed(root / f"space-{v}{j}.npz", **data)
    write(f"space-{v}{j}.csv", logs)


if __name__ == "__main__":
    for v in sys.argv[1]:
        for j in list(map(int, sys.argv[2:])) or range(3):
            run(v, j)
