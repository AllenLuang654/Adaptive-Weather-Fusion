"""Paired difference of spatial penalties with labels thinned over a fixed span."""

import csv
import sys

import numpy as np

from revision_stats import weights
from study import OUT, root, write
from tables import table


def pack():
    rows = []
    a = {}
    for v in "TZ":
        for j in (1, 2):
            p = root / f"control-thin-{v}5-{j}"
            with p.with_suffix(".csv").open() as f:
                rows.extend(csv.DictReader(f))
            for m, x in np.load(p.with_suffix(".npz")).items():
                a[f"{v}{j}_{m}"] = x
    assert len(rows) == 40
    write("thinned-fits.csv", rows)
    np.savez_compressed(OUT / "thinned.npz", **a)


def run():
    a = np.load(OUT / "controls.npz")
    b = np.load(OUT / "thinned.npz")
    idx = np.random.default_rng(841).integers(5, size=(5000, 5))
    rows = []
    tab = []
    for v in "TZ":
        for j, (start, end) in enumerate([(122, 244), (244, 398)], 1):
            w = weights((end - start,), 14)

            def score(x):
                return np.sqrt(x.mean(1)).mean(), np.take_along_axis(
                    np.sqrt(w @ x.T), idx, axis=1
                ).mean(1)

            def penalty(d):
                return tuple(
                    i - jj for i, jj in zip(score(d["Space"]), score(d["Joint"]))
                )

            full, fb = penalty(
                {m: a[f"{v}5_{m}"][:, start:end] for m in ["Space", "Joint"]}
            )
            thin, tb = penalty({m: b[f"{v}{j}_{m}"] for m in ["Space", "Joint"]})
            lo, hi = np.percentile(tb - fb, [2.5, 97.5])
            rows.append(
                dict(
                    var=v,
                    period=j + 1,
                    full=full,
                    thin=thin,
                    change=thin - full,
                    lo=lo,
                    hi=hi,
                )
            )
            c = 1000 if v == "T" else 1
            tab.append(
                [v, str(j + 1), str(196 if j == 1 else 318)]
                + ["$%+.3f$" % (z * c) for z in (full, thin, thin - full)]
                + ["$[%.3f,%.3f]$" % (lo * c, hi * c)]
            )
    write("thinning.csv", rows)
    table("ctrlsize", tab)


if __name__ == "__main__":
    if "pack" in sys.argv:
        pack()
    run()
