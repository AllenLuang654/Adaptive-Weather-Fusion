"""Hold the common direction fixed and calibrate the amplitude for each DH5."""

import numpy as np

from expand import segment, split, standardize, trailing, tune
from spatial import SEEDS
from study import OUT, apply, convex, features, fit, history, write


def run():
    raw = np.load(OUT / "spatial.npz")
    logs = []
    series = {}
    for v in "TZ":
        f, e, a, g, d = segment(v, 2)
        folds = []
        for j in range(3):
            tr, va, te = split(j)
            dev, norm, scale = standardize(f, e, a, tr)
            x = features(dev, history(norm, d, 5), g, "DH5")
            p = (e * convex(e[tr], a)).sum(-1)
            bias = trailing(p, 5, 5)
            beta = tune(p, -bias, a, va)
            row = []
            for idx, seed in enumerate(SEEDS):
                model, step, _ = fit(x, norm, a, seed, 500, tr, va)
                val = (apply(model, x[va]) * e[va]).sum(-1)
                gamma = tune(val, -bias[va], a, slice(None))
                test = (apply(model, x[te]) * e[te]).sum(-1)

                def scored(z):
                    return ((z**2) * a).mean(1, dtype="f8")

                sl = slice(te.start - 304, te.stop - 304)
                np.testing.assert_allclose(
                    scored(test - beta * bias[te]), raw[v + "DH5BC"][idx, sl], rtol=1e-7
                )
                row.append(scored(test - gamma * bias[te]))
                logs.append(
                    dict(var=v, fold=j, seed=seed, step=step, beta=beta, gamma=gamma)
                )
            print(v, j, beta, np.mean([r["gamma"] for r in logs[-5:]]), flush=True)
            folds.append(np.array(row))
        series[v + "Refit"] = np.concatenate(folds, 1)
    write("calibration.csv", logs)
    np.savez_compressed(OUT / "calibration.npz", **series)


if __name__ == "__main__":
    run()
