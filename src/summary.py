"""Summarize seeds and quantify paired differences on the issue-time axis."""

import csv
import sys

import numpy as np

from study import OUT, write


def load(name):
    with open(OUT / name, newline="") as f:
        return list(csv.DictReader(f))


def group(name, keys):
    groups = {}
    for r in load(name):
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in groups.items():
        row = dict(zip(keys, key))
        for k in rs[0]:
            if k in keys or k == "seed":
                continue
            x = np.array([float(r[k]) for r in rs])
            row[k] = x.mean()
            if k == "rmse":
                row["seed_sd"] = x.std(ddof=1) if len(x) > 1 else 0
        out.append(row)
    return out


def bootstrap(n, block):
    rng = np.random.default_rng(2026)
    starts = rng.integers(n, size=(5000, (n + block - 1) // block, 1))
    return ((starts + np.arange(block)) % n).reshape(5000, -1)[:, :n]


def analyze(variables):
    scores, contrasts = [], []
    for v in variables:
        acc = group(v + ".csv", ["var", "day", "model"])
        scores.extend(acc)
        loss = np.load(OUT / (v + "-mse.npz"))
        for block in (6, 14, 28):
            indices = bootstrap(154, block)
            for d in sorted(set(int(r["day"]) for r in acc)):
                vals = {}
                for row in acc:
                    if int(row["day"]) != d:
                        continue
                    m = row["model"]
                    issue_mse = loss[m + str(d)]
                    assert issue_mse.shape[1] == 154
                    assert abs(np.sqrt(issue_mse.mean(1)).mean() - row["rmse"]) < 1e-7
                    vals[m] = (
                        row["rmse"],
                        np.sqrt(issue_mse[:, indices].mean(-1)).mean(0),
                    )
                pairs = [
                    ("DH5", "D"),
                    ("DH5", "Simplex"),
                    ("D", "Simplex"),
                    ("DH5", "Mean"),
                    ("Simplex", "Mean"),
                    ("D", "Mean"),
                    ("Rolling", "Simplex"),
                ]
                if v != "F":
                    pairs += [
                        ("DH1", "D"),
                        ("DH10", "D"),
                        ("DH1", "DH10"),
                        ("H", "Geo"),
                        ("D", "Geo"),
                        ("Fixed1", "Fixed10"),
                        ("DH5", "CNN"),
                        ("DH5", "Affine"),
                    ]
                for m, n in pairs:
                    low, high = np.percentile(vals[m][1] - vals[n][1], [2.5, 97.5])
                    contrasts.append(
                        dict(
                            var=v,
                            day=d,
                            method=m,
                            reference=n,
                            block_starts=block,
                            diff=vals[m][0] - vals[n][0],
                            lo=low,
                            hi=high,
                        )
                    )
    write("scores.csv", scores)
    write("contrasts.csv", contrasts)
    write("tails.csv", group("events.csv", ["day", "model", "side"]))


if __name__ == "__main__":
    analyze(sys.argv[1:] or ["T", "Z", "F"])
