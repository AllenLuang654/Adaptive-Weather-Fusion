"""Retrospective controls with matched issue times, train-only statistics and five seeds."""

import csv
import sys

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit

from expand import segment, split, standardize, trailing, tune
from spatial import SEEDS, Joint, make_inputs
from study import OUT, convex, features, fit, history, root


def direction(z, lat):
    # Geostrophic flow direction approximated from current forecast mean, no reference.
    h = z.reshape(-1, 64, 32)
    cos = np.cos(np.deg2rad(lat))
    sign = np.sign(lat)
    u = -sign * (np.roll(h, -1, 2) - np.roll(h, 1, 2))
    v = sign * (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / cos
    best = np.full_like(h, -np.inf)
    di = np.zeros_like(h, dtype=int)
    dj = np.zeros_like(di)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == j == 0:
                continue
            dot = (i * cos * u + j * v) / np.hypot(i * cos, j)
            use = (dot > best) & (dot > 0) & (np.abs(lat) >= 10) & (np.abs(lat) <= 80)
            di[use] = i
            dj[use] = j
            best[use] = dot[use]
    x, y = np.indices((64, 32))
    return [
        (((x + k * di) % 64) * 32 + y + k * dj).reshape(len(z), -1) for k in (-1, 1)
    ]


class Control(Joint):
    def __init__(self, m):
        super().__init__("Space" if m.startswith("Space") else "Joint")
        if m in ("LocalFast", "LocalSlow", "Up", "Down"):
            self.mask[12:15] = 1
        if m.endswith(("Reg", "Scale")):
            self.mask *= float((12 / self.mask.sum()) ** 0.5)
        self.member = m == "Member"

    def forward(self, x):
        out = super().forward(x)
        if self.member:
            return torch.cat((out[..., :3], out[..., :3] * out[..., 3:]), -1)
        return out


@torch.no_grad()
def probe(net, x):
    z = net.net[0](torch.from_numpy(x) * net.mask)
    return z.var(0, unbiased=False).mean().item(), (z.abs() > 2).float().mean().item()


@torch.no_grad()
def parts(net, x, e, b, member):
    z = net.net(torch.from_numpy(x) * net.mask)
    w = z[..., :3].softmax(-1).numpy()
    return (w * e).sum(-1), z[..., 3].numpy(), (w * member).sum(-1) if net.member else b


def calibrate(err, z, b, a):
    def loss(k):
        return ((err - expit(z + k) * b) ** 2 * a).mean(dtype="f8")

    grid = np.linspace(-8, 8, 33)
    i = int(np.argmin([loss(k) for k in grid]))
    opt = minimize_scalar(
        loss, method="bounded", bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 32)])
    )
    return min((0.0, opt.x, -8.0, 8.0), key=loss)


def persist(tag, data, logs):
    np.savez_compressed(root / f"control-{tag}.npz", **data)
    with open(root / f"control-{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=logs[0].keys())
        w.writeheader()
        w.writerows(logs)


def run(v, k, j, thin=False):
    tr, va, te = split(j)
    first = tr.start
    if thin:
        days = np.rint(np.linspace(0, (tr.stop - tr.start) // 2 - 1, 37)).astype(int)
        tr = (first + 2 * days[:, None] + np.arange(2)).ravel()
        assert len(set(tr)) == 74
    f, e, a, g, d = segment(v, k)
    dev, norm, scale = standardize(f, e, a, tr)
    signed = trailing(norm, d, 5)
    b0 = (e * convex(e[tr], a)).sum(-1)
    b = trailing(b0, d, 5)
    beta = tune(b0, -b, a, va)
    target = np.concatenate([norm, (b / scale)[..., None]], -1).astype("f4")
    x = make_inputs(
        features(dev, history(norm, d, 5), g, "DH5"), signed, np.zeros_like(dev)
    )
    modes = ["Joint", "Space"]
    if d == 5 and not thin:
        modes += [
            "JointReg",
            "SpaceReg",
            "SpaceScale",
            "SpaceDecay",
            "LocalFast",
            "LocalSlow",
            "Member",
            "Up",
            "Down",
        ]
        sf, se, _, _, _ = segment(v, 0)
        short = se / standardize(sf, se, a, tr)[2]
        del sf, se
        z = segment("Z", 2)[0].mean(-1)
        up, down = direction(z, np.load(root / "Z.npz")["lat"])
        old = np.load(OUT / "spatial.npz")
    data = {}
    logs = []
    ids = np.random.default_rng(615).integers(0, len(x[tr]) * 2048, 32768)

    def save(m, err):
        mse = (err**2 * a).mean(1, dtype="f8")
        assert np.isfinite(mse).all()
        data.setdefault(m, []).append(mse)

    save("BC", b0[te] - beta * b[te])
    for m in modes:
        if m in ("LocalFast", "LocalSlow"):
            x[:, :, 12:15] = trailing(short, 1, 0 if m == "LocalFast" else 5, 1).clip(
                -6, 6
            )
        elif m in ("Up", "Down"):
            x[:, :, 12:15] = np.take_along_axis(
                signed, (up if m == "Up" else down)[..., None], axis=1
            ).clip(-6, 6)
        else:
            x[:, :, 12:15] = 0
        assert np.isfinite(x[first : te.stop]).all()
        y = np.concatenate([norm, signed], -1) if m == "Member" else target
        probe_x = x[tr].reshape(-1, 69)[ids]
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = Control(m)
            var0, sat0 = probe(net, probe_x)
            net, step, score = fit(
                x,
                y,
                a,
                seed,
                500,
                tr,
                va,
                custom=net,
                decay=m.endswith(("Decay", "Reg")),
            )
            var, sat = probe(net, probe_x)
            with torch.no_grad():
                er = (
                    net(torch.from_numpy(probe_x)).numpy()
                    * y[tr].reshape(-1, y.shape[-1])[ids]
                ).sum(-1)
            train = np.sqrt(np.average(er**2, weights=a[ids % 2048])) * scale

            def output(sl):
                return parts(net, x[sl], e[sl], b[sl], signed[sl] * scale)

            t, z, field = output(te)
            save(m, t - expit(z) * field)
            offset = ""
            if d == 5 and not thin and m in ("Joint", "Member"):
                offset = calibrate(*output(va), a)
                save(m + "Cal", t - expit(z + offset) * field)
            logs.append(
                dict(
                    var=v,
                    day=d,
                    fold=j,
                    model=m,
                    seed=seed,
                    step=step,
                    train=train,
                    valid=np.sqrt(score) * scale,
                    var0=var0,
                    sat0=sat0,
                    variance=var,
                    sat=sat,
                    offset=offset,
                )
            )
        if d == 5 and not thin and m in ("Joint", "Space"):
            np.testing.assert_allclose(
                data[m], old[v + m][:, te.start - 304 : te.stop - 304], rtol=3e-6
            )
        print(v, d, j, m, np.sqrt(np.mean(data[m], 1)).mean(), flush=True)
    persist(("thin-" if thin else "") + f"{v}{d}-{j}", data, logs)


if __name__ == "__main__":
    if sys.argv[1] == "thin":
        for v in "TZ":
            for j in (1, 2):
                run(v, 2, j, True)
        sys.exit(0)
    for v in sys.argv[1]:
        for j in list(map(int, sys.argv[2:])) or range(3):
            for k in (2, 0, 1):
                run(v, k, j)
