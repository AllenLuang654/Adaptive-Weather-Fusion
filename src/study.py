"""Gate training and evaluation. Run from the repository root."""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn

from fetch import root

torch.set_num_threads(1)
OUT = Path("results")
OUT.mkdir(exist_ok=True)
train, val, test = slice(68, 386), slice(426, 508), slice(548, 702)
seeds = [11, 29, 47]
configs = {"Geo": 5, "D": 5, "H": 5, "DH1": 1, "DH5": 5, "DH10": 10}


def history(err, d, lag, width=28):
    # Last eligible initialization, inclusive. Earlier incomplete rows remain NaN.
    cut = np.arange(len(err)) - 2 * (d + lag) + 1
    cs = np.concatenate(
        [np.zeros_like(err[:1], dtype="f8"), np.cumsum(err.astype("f8") ** 2, axis=0)]
    )
    out = np.full_like(err, np.nan)
    ok = cut >= width
    out[ok] = np.sqrt((cs[cut[ok]] - cs[cut[ok] - width]) / width)
    return out


def features(dev, hist, geo, name):
    z = np.zeros_like(dev)
    D = np.clip(dev, -6, 6) if "D" in name else z
    if "H" in name:
        h = np.log(np.maximum(hist, 1e-6))
        h = h - h.mean(-1, keepdims=True)
    else:
        h = z
    return np.concatenate([np.broadcast_to(geo, dev.shape), D, h], axis=-1).astype("f4")


def gate(size=9):
    return nn.Sequential(
        nn.Linear(size, 16), nn.Tanh(), nn.Linear(16, 3), nn.Softmax(dim=-1)
    )


def fit(x, e, a, seed, steps, training=train, validation=val, custom=None, decay=False):
    torch.manual_seed(seed)
    net = gate(x.shape[-1]) if custom is None else custom
    opt = (
        torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.01)
        if decay
        else torch.optim.Adam(net.parameters(), lr=0.012)
    )

    def tensors(sl):
        return [torch.from_numpy(b[sl].reshape(-1, b.shape[-1])) for b in (x, e)] + [
            torch.from_numpy(
                np.tile(a, len(x[sl])) if a.ndim == 1 else a[sl].reshape(-1)
            )
        ]

    X, E, A = tensors(training)
    V, R, B = tensors(validation)
    best = np.inf
    for j in range(1, steps + 1):
        idx = torch.randint(len(X), (2048,))
        loss = ((net(X[idx]) * E[idx]).sum(-1).square() * A[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if j % 50 == 0:
            with torch.no_grad():
                mse = (((net(V) * R).sum(-1) ** 2 * B).mean()).item()
                if mse < best:
                    save = {k: t.clone() for k, t in net.state_dict().items()}
                    best = mse
                    step = j
    net.load_state_dict(save)
    return net, step, best


@torch.no_grad()
def apply(net, x):
    return np.concatenate(
        [net(torch.from_numpy(chunk)).numpy() for chunk in np.array_split(x, 12)]
    )


def convex(e, a):
    mat = np.einsum("tni,tnj,n->ij", e.astype("f8"), e, a) / (len(e) * len(a))
    mat /= np.trace(mat)
    opt = minimize(
        lambda w: w @ mat @ w,
        np.ones(3) / 3,
        method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        tol=1e-12,
    )
    assert opt.success
    return opt.x


def areas(lat, lon):
    assert np.all(np.diff(lat) > 0)
    edges = np.r_[-90, (lat[:-1] + lat[1:]) / 2, 90]
    w = np.diff(np.sin(np.deg2rad(edges)))
    a = np.tile(w / w.mean(), len(lon)).astype("f4")
    assert a.min() > 0 and np.isclose(a.mean(), 1.0)
    y, x = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon))
    geo = np.stack([np.sin(y), np.sin(x), np.cos(x)], -1).reshape(-1, 3).astype("f4")
    return a, geo


def events(d):
    climate = np.load(root / "climate.npy")
    t = np.arange(test.start, test.stop)
    date = np.datetime64("2020-01-01T00") + (t * 12 + 24 * d).astype("timedelta64[h]")
    i = (date.astype("datetime64[M]").astype(int) % 12) * 2 + t % 2
    return climate[i].reshape(len(i), 2, -1)


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def run(v, smoke=False):
    fine = v == "F"
    z = np.load(root / (v + ".npz"))
    data = z["data"]
    a, geo = areas(z["lat"], z["lon"])
    first = int(z["first"])
    sl = slice(test.start - first, test.stop - first)
    rows, logs, series, ev = [], [], {}, []
    for k, d in enumerate(z["days"]):
        if smoke and k > 0:
            break
        t0 = time.time()
        b = data[k].reshape(len(data[k]), -1, 4)
        e = b[:, :, :3] - b[:, :, 3:]
        tag = ("T" if fine else v) + str(d)
        obs = b[sl, :, 3]
        if fine:
            saved = np.load(root / (tag + "base.npz"))
            scale, iw, cw = [saved[key] for key in ("scale", "iw", "cw")]
        else:
            rms = np.sqrt((e[train] ** 2 * a[None, :, None]).mean((0, 1), dtype="f8"))
            scale = float(rms.mean())
            iw = (1 / rms) / sum(1 / rms)
            cw = convex(e[train], a)
            if not smoke:
                np.savez(root / (tag + "base.npz"), scale=scale, iw=iw, cw=cw)
        norm = (e / float(scale)).astype("f4")
        # No verifying value is used to compute current-model contrasts.
        forecasts = b[:, :, :3]
        dev = (forecasts - forecasts.mean(-1, keepdims=True)) / float(scale)
        rm = history(norm, d, 5)
        ri = 1 / np.maximum(rm[sl], 1e-6)
        baselines = dict(zip(["GraphCast", "FuXi", "Pangu"], np.eye(3)))
        baselines.update(
            Mean=np.ones(3) / 3,
            Inverse=iw,
            Simplex=cw,
            Rolling=ri / ri.sum(-1, keepdims=True),
        )
        if not fine:
            # Affine least squares with sum-to-one constraint and no intercept.
            q = e[train].astype("f8")
            mat = np.einsum("tni,tnj,n->ij", q, q, a)
            coef = np.linalg.solve(mat, np.ones(3))
            baselines["Affine"] = coef / coef.sum()
        if v == "T":
            thresholds = events(d)

        def score(name, w, seed=0):
            assert (
                np.isfinite(w).all()
                and (name == "Affine" or np.min(w) >= -1e-6)
                and np.max(np.abs(w.sum(-1) - 1)) < 1e-5
            )
            diff = (e[sl] * w).sum(-1)
            m = ((diff**2) * a).mean(1, dtype="f8")
            series.setdefault(name + str(d), []).append(m)
            ww = w if w.ndim == 1 else (w * a[None, :, None]).mean((0, 1), dtype="f8")
            rows.append(
                dict(
                    var=v,
                    day=d,
                    model=name,
                    seed=seed,
                    rmse=np.sqrt(m.mean()),
                    mae=np.mean(np.abs(diff) * a, dtype="f8"),
                    bias=np.mean(diff * a, dtype="f8"),
                    graph=ww[0],
                    fuxi=ww[1],
                    pangu=ww[2],
                )
            )
            if v == "T":
                for j, side in enumerate(["cold", "hot"]):
                    op = np.less if j == 0 else np.greater
                    y = op(obs, thresholds[:, j])
                    p = op(obs + diff, thresholds[:, j])
                    hit, miss, false = [
                        (a * mask).sum(dtype="f8") for mask in (p & y, ~p & y, p & ~y)
                    ]
                    ev.append(
                        dict(
                            day=d,
                            model=name,
                            seed=seed,
                            side=side,
                            count=int(y.sum()),
                            csi=hit / (hit + miss + false),
                            pod=hit / (hit + miss),
                            far=false / (hit + false),
                            conditional_rmse=np.sqrt(
                                np.sum(diff**2 * a * y, dtype="f8") / (hit + miss)
                            ),
                        )
                    )
            if (
                not fine
                and name in ["DH5", "D", "Simplex"]
                and seed in [0, 11]
                and not smoke
            ):
                np.savez(
                    root / f"map{v}{d}{name}.npz",
                    error=(diff**2).mean(0),
                    weights=w.mean(0) if w.ndim == 3 else w,
                )

        for n, w in baselines.items():
            score(n, w)
        for name, lag in dict(configs, CNN=5).items():
            if fine and name not in ["D", "DH5"]:
                continue
            h = rm if lag == 5 else history(norm, d, lag)
            x = features(dev, h, geo, name)
            if name == "CNN":
                # Linear projection of a 3x3 patch = shared spatial convolution.
                # Append centre coordinates. Wrap longitude and replicate at pole edges.
                field = np.clip(dev.reshape(len(dev), 64, 32, 3), -6, 6)
                pad = np.pad(field, ((0, 0), (1, 1), (0, 0), (0, 0)), mode="wrap")
                pad = np.pad(pad, ((0, 0), (0, 0), (1, 1), (0, 0)), mode="edge")
                x = np.concatenate(
                    [x[..., :3]]
                    + [
                        pad[:, i : i + 64, j : j + 32].reshape(dev.shape)
                        for i in range(3)
                        for j in range(3)
                    ],
                    -1,
                )
            assert np.isfinite(x[sl]).all()
            for s in seeds[:1] if smoke else seeds:
                file = root / f"{tag}-{name}-{s}.pt"
                if fine:
                    net = gate()
                    net.load_state_dict(torch.load(file, weights_only=True))
                else:
                    net, step, best = fit(x, norm, a, s, 50 if smoke else 500)
                    logs.append(
                        dict(
                            var=v,
                            day=d,
                            model=name,
                            seed=s,
                            step=step,
                            valid_rmse=np.sqrt(best) * scale,
                        )
                    )
                    if not smoke:
                        torch.save(net.state_dict(), file)
                score(name, apply(net, x[sl]), s)
                if not fine and name == "DH5":
                    for alt in [1, 10]:
                        altx = features(dev[sl], history(norm, d, alt)[sl], geo, name)
                        score("Fixed" + str(alt), apply(net, altx), s)
            del x
        print(
            v,
            d,
            round(time.time() - t0, 2),
            [
                (r["model"], round(float(r["rmse"]), 4))
                for r in rows
                if r["day"] == d and r["seed"] in (0, 11)
            ],
            flush=True,
        )
    if not smoke:
        write(v + ".csv", rows)
        if ev:
            write("events.csv", ev)
        if logs:
            write(v + "-training.csv", logs)
        np.savez(OUT / (v + "-mse.npz"), **series)


if __name__ == "__main__":
    for v in sys.argv[1:]:
        run("T" if v == "smoke" else v, v == "smoke")
