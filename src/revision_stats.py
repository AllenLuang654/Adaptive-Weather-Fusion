"""Paired block resampling for chronological folds and factorial sensitivity."""

import sys
from functools import lru_cache

import numpy as np

from expand import delays, windows
from study import OUT, write
from summary import load

days = [1, 3, 5, 7, 10]
ranges = [(0, 122), (122, 244), (244, 398)]
pairs = [
    ("DH5", "D"),
    ("DH5", "Simplex"),
    ("DH5", "Shift"),
    ("Debias", "DH5"),
    ("DH5BC", "DBC"),
    ("DH5BC", "Debias"),
    ("Debias", "Simplex"),
    ("DH5", "Shrink"),
    ("DH5BC", "DH5"),
]


@lru_cache(None)
def weights(lengths, block):
    rng = np.random.default_rng(266)
    chunks = []
    for n in lengths:
        s = rng.integers(n, size=(5000, (n + block - 1) // block, 1))
        ids = ((s + np.arange(block)) % n).reshape(5000, -1)[:, :n]
        counts = np.zeros((len(ids), n))
        np.add.at(counts, (np.arange(len(ids))[:, None], ids), 1)
        assert (counts.sum(1) == n).all()
        chunks.append(counts)
    return np.concatenate(chunks, axis=1) / sum(lengths)


def score(arr, W):
    assert np.isfinite(arr).all() and arr.shape[1] == W.shape[1]
    return np.sqrt(arr.mean(1)).mean(), np.sqrt(W @ arr.T).mean(1)


def pack():
    for mode in ["forward", "factorial"]:
        full = {}
        logs = []
        params = []
        for v in "TZ":
            for k, d in enumerate(days):
                tag = f"{mode}-{v}{k}"
                a = np.load(OUT / (tag + ".npz"))
                for m in a.files:
                    full[f"{v}_{d}_{m}"] = a[m]
                logs += load(tag + ".csv")
                if mode == "forward":
                    params += load("coef-" + v + str(k) + ".csv")
        if params:
            write("coefficients.csv", params)
        assert len(logs) == (210 if mode == "forward" else 510)
        write(mode + "-training.csv", logs)
        np.savez_compressed(OUT / (mode + ".npz"), **full)


def forward():
    data = np.load(OUT / "forward.npz")
    scores = []
    cis = []
    joint = []
    for v in "TZ":
        for d in days:
            methods = {
                k.split("_")[2]: data[k]
                for k in data.files
                if k.startswith(f"{v}_{d}_")
            }
            for fold, (s, t) in enumerate(ranges + [(0, 398)]):
                for block in [6, 14, 28] if fold == 3 else [14]:
                    w = weights((122, 122, 154) if fold == 3 else (t - s,), block)
                    result = {m: score(y[:, s:t], w) for m, y in methods.items()}
                    if block == 14:
                        for m, (x, _) in result.items():
                            scores.append(
                                dict(var=v, day=d, fold=fold, model=m, rmse=x, n=t - s)
                            )
                    for m, base in pairs:
                        point = result[m][0] - result[base][0]
                        boot = result[m][1] - result[base][1]
                        lo, hi = np.percentile(boot, [2.5, 97.5])
                        row = dict(
                            var=v,
                            day=d,
                            fold=fold,
                            block=block,
                            method=m,
                            reference=base,
                            diff=point,
                            lo=lo,
                            hi=hi,
                            simlo="",
                            simhi="",
                        )
                        if fold == 3 and block == 14 and m == "DH5" and base == "D":
                            joint.append((row, point, boot))
                        cis.append(row)
    # Max standardized deviations across all ten primary comparisons.
    critical = np.quantile(
        np.max([np.abs(b - t) / b.std(ddof=1) for _, t, b in joint], axis=0), 0.95
    )
    assert len(joint) == 10
    for row, t, b in joint:
        row.update(
            simlo=t - critical * b.std(ddof=1), simhi=t + critical * b.std(ddof=1)
        )
    write("forward-scores.csv", scores)
    write("forward-ci.csv", cis)
    print("joint multiplier", critical)


def factorial():
    W = weights((154,), 14)
    data = np.load(OUT / "factorial.npz")
    rows = []
    for v in "TZ":
        for d in days:
            ref, rb = score(data[f"{v}_{d}_D"], W)
            for window in windows:
                for lag in delays:
                    y, boot = score(data[f"{v}_{d}_W{window}L{lag}"], W)
                    lo, hi = np.percentile(boot - rb, [2.5, 97.5])
                    rows.append(
                        dict(
                            var=v,
                            day=d,
                            delay=lag,
                            window=window,
                            rmse=y,
                            baseline=ref,
                            diff=y - ref,
                            pct=100 * (y / ref - 1),
                            lo=lo,
                            hi=hi,
                        )
                    )
    write("factorial-scores.csv", rows)


if __name__ == "__main__":
    if "pack" in sys.argv:
        pack()
    forward()
    factorial()
