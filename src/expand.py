"""Forward evaluation, location controls and matched window-by-lag refits."""

import sys

import numpy as np
import torch

from study import (
    OUT,
    apply,
    areas,
    convex,
    features,
    fit,
    gate,
    history,
    root,
    seeds,
    write,
)

starts = (304, 426, 548, 702)
windows = (3, 7, 14, 28)
delays = (0, 1, 5, 10)


def split(j):
    b = starts[j]
    return slice(68, b - 162), slice(b - 122, b - 40), slice(b, starts[j + 1])


def trailing(err, d, lag, width=28):
    z = np.concatenate([np.zeros_like(err[:1]), err.cumsum(0, dtype="f8")])
    end = np.arange(len(err)) + 1 - 2 * (d + lag)
    ok = end >= width
    bias = np.full_like(err, np.nan)
    bias[ok] = (z[end[ok]] - z[end[ok] - width]) / width
    return bias


def segment(v, k):
    pack = np.load(root / (v + ".npz"))
    a, g = areas(pack["lat"], pack["lon"])
    f = pack["data"][k].reshape(702, -1, 4)
    return f[:, :, :3], f[:, :, :3] - f[:, :, 3:], a, g, int(pack["days"][k])


def standardize(f, e, a, tr):
    scale = float(
        np.sqrt((e[tr] ** 2 * a[None, :, None]).mean((0, 1), dtype="f8")).mean()
    )
    return (f - f.mean(-1, keepdims=True)) / scale, e / scale, scale


def network_scores(
    x, norm, e, a, scale, tr, va, te, load_tag=None, steps=500, correction=None
):
    series = []
    fits = []
    adjusted = []
    assert all(np.isfinite(x[sl]).all() for sl in [tr, va, te])
    for seed in seeds:
        if load_tag:
            model = gate()
            model.load_state_dict(
                torch.load(root / f"{load_tag}-{seed}.pt", weights_only=True)
            )
        else:
            model, step, score = fit(x, norm, a, seed, steps, tr, va)
            fits.append(dict(seed=seed, step=step, valid_rmse=np.sqrt(score) * scale))
        weights = apply(model, x[te])
        assert np.allclose(weights.sum(-1), 1.0, atol=1e-6)
        diff = (e[te] * weights).sum(-1)
        series.append((diff**2 * a).mean(1, dtype="f8"))
        if correction is not None:
            adjusted.append((((diff - correction) ** 2) * a).mean(1, dtype="f8"))
    return np.array(series), fits, np.array(adjusted)


def tune(base, delta, a, va):
    # Bounded scalar least squares. The fit only uses validation dates.
    ratio = -(a * base[va] * delta[va]).sum(dtype="f8") / (a * delta[va] ** 2).sum(
        dtype="f8"
    )
    return float(np.clip(ratio, 0, 1))


def baselines(e, a, d, tr, va, te, h):
    c = convex(e[tr], a)
    b = (e * c).sum(-1)
    inv = 1 / np.maximum(h, 1e-6)
    r = (e * inv / inv.sum(-1, keepdims=True)).sum(-1)
    bias = trailing(b, d, 5)
    alpha = tune(b, r - b, a, va)
    beta = tune(b, -bias, a, va)
    errors = {
        "Mean": e.mean(-1),
        "Simplex": b,
        "Rolling": r,
        "Shrink": b + alpha * (r - b),
        "Debias": b - beta * bias,
    }
    return (
        {m: (v[te] ** 2 * a).mean(1, dtype="f8")[None] for m, v in errors.items()},
        alpha,
        beta,
        beta * bias[te],
    )


def forward(v, k, steps=500):
    f, e, a, g, d = segment(v, k)
    runs = []
    losses = {}
    coeffs = []
    for j in range(3):
        tr, va, te = split(j)
        dev, norm, scale = standardize(f, e, a, tr)
        h = history(norm, d, 5)
        mses, alpha, beta, correction = baselines(e, a, d, tr, va, te, h)
        coeffs.append(dict(var=v, day=d, fold=j, alpha=alpha, beta=beta))
        for m in ["D", "DH5", "Shift"]:
            # Rotate only the history by 32 longitude rows, leaving latitude unchanged.
            hist = np.roll(h, 32 * 32, axis=1) if m == "Shift" else h
            x = features(dev, hist, g, "DH5" if m == "Shift" else m)
            tag = f"{v}{d}-{m}" if j == 2 and m != "Shift" else None
            mses[m], logs, adj = network_scores(
                x, norm, e, a, scale, tr, va, te, tag, steps, correction
            )
            if m != "Shift":
                mses[m + "BC"] = adj
            runs.extend(dict(var=v, day=d, fold=j, model=m, **r) for r in logs)
        if j == 2:
            original = np.load(OUT / f"{v}-mse.npz")
            for m in ["Simplex", "Mean", "D", "DH5", "Rolling"]:
                np.testing.assert_allclose(
                    mses[m], original[m + str(d)], rtol=2e-6, atol=1e-9
                )
        for m, arr in mses.items():
            losses.setdefault(m, []).append(arr)
    return (
        {m: np.concatenate(values, axis=1) for m, values in losses.items()},
        runs,
        coeffs,
    )


def factorial(v, k, steps=500):
    f, e, a, g, d = segment(v, k)
    _, va, te = split(2)
    tr = slice(96, 386)
    dev, norm, scale = standardize(f, e, a, tr)
    runs = []
    losses = {}
    for w, lag in [(0, 0)] + [(w, lag_days) for w in windows for lag_days in delays]:
        h = history(norm, d, lag, 2 * w) if w else np.zeros_like(dev)
        x = features(dev, h, g, "DH5" if w else "D")
        m = f"W{w}L{lag}" if w else "D"
        losses[m], logs, _ = network_scores(
            x, norm, e, a, scale, tr, va, te, steps=steps
        )
        runs.extend(dict(var=v, day=d, window=w, delay=lag, **r) for r in logs)
    return losses, runs


def run(v, mode, indices):
    for k in indices:
        results = (forward if mode == "forward" else factorial)(v, k)
        tag = f"{mode}-{v}{k}"
        np.savez_compressed(OUT / f"{tag}.npz", **results[0])
        write(tag + ".csv", results[1])
        if mode == "forward":
            write("coef-" + v + str(k) + ".csv", results[2])
        print("complete", tag, len(results[1]), flush=True)


if __name__ == "__main__":
    if "smoke" in sys.argv:
        for fn in [forward, factorial]:
            res = fn("T", 2, 50)
            print(fn.__name__, len(res[1]), res[0]["D"].shape)
    else:
        for v in sys.argv[2]:
            run(v, sys.argv[1], list(map(int, sys.argv[3:])) or range(5))
