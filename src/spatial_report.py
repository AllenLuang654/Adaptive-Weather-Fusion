"""Numerical report for the review extensions. No raw weather needed."""

import sys

import numpy as np

from revision_stats import weights
from study import OUT, root, write
from summary import load
from tables import table

labels = {"DBC": "D+BC", "DH5BC": "DH5+BC"}
methods = "D DH5 BC DBC DH5BC Unsigned Signed Joint Current Space Slow Fast".split()
pairs = [
    ("DH5", "D"),
    ("DH5BC", "DBC"),
    ("DH5BC", "BC"),
    ("Signed", "Unsigned"),
    ("Joint", "Signed"),
    ("Joint", "DH5BC"),
    ("Joint", "BC"),
    ("Current", "Joint"),
    ("Space", "Current"),
    ("Space", "Joint"),
    ("Fast", "Space"),
    ("Fast", "Slow"),
    ("Refit", "DH5BC"),
]


def pack():
    full = {}
    logs = []
    for v in "TZ":
        parts = []
        for j in range(3):
            parts.append(dict(np.load(root / f"space-{v}{j}.npz")))
            logs += load(f"space-{v}{j}.csv")
        for m in methods:
            full[v + m] = np.concatenate([p[m] for p in parts], axis=1)
    assert len(logs) == 270
    np.savez_compressed(OUT / "spatial.npz", **full)
    write("spatial-training.csv", logs)


def analyze():
    raw = dict(np.load(OUT / "spatial.npz"))
    raw.update(dict(np.load(OUT / "calibration.npz")))
    draws = np.random.default_rng(841).integers(5, size=(5000, 5))
    w = weights((122, 122, 154), 14)
    scores = []
    cis = []
    for v in "TZ":
        stats = {}
        for m in methods + ["Refit"]:
            a = raw[v + m]
            assert a.shape == (1 if m == "BC" else 5, 398)
            assert np.isfinite(a).all() and (a >= 0).all()
            x = np.sqrt(a.mean(1))
            pooled = x.mean()
            b = np.sqrt(w @ a.T)
            crossed = (
                b.mean(1)
                if len(x) == 1
                else np.take_along_axis(b, draws, axis=1).mean(1)
            )
            stats[m] = pooled, b.mean(1), crossed
            scores.append(
                dict(
                    var=v,
                    model=m,
                    pooled=pooled,
                    sd=x.std(ddof=1) if len(x) > 1 else "",
                    **{
                        f"p{j}": np.sqrt(z.mean(1)).mean()
                        for j, z in enumerate(np.split(a, [122, 244], axis=1))
                    },
                )
            )
        for m, n in pairs:
            t, cond, joint = [x - y for x, y in zip(stats[m], stats[n])]
            lo, hi = np.percentile(cond, [2.5, 97.5])
            cl, ch = np.percentile(joint, [2.5, 97.5])
            cis.append(
                dict(
                    var=v, model=m, base=n, diff=t, lo=lo, hi=hi, crosslo=cl, crosshi=ch
                )
            )
    write("spatial-scores.csv", scores)
    write("spatial-ci.csv", cis)
    rows = []
    for m in methods + ["Refit"]:
        row = [labels.get(m, m)]
        for r in scores:
            if r["model"] == m:
                row.extend(
                    [
                        format(r[k], ".5f" if r["var"] == "T" else ".3f")
                        if r[k] != ""
                        else "--"
                        for k in ["p0", "p1", "p2", "pooled", "sd"]
                    ]
                )
        rows.append(row)
    table("spacerows", rows)
    rows = []
    for m, n in pairs:
        row = [labels.get(m, m), labels.get(n, n)]
        for r in cis:
            if r["model"] == m and r["base"] == n:
                a, b, c, d, e = [
                    r[k] * (1000 if r["var"] == "T" else 1)
                    for k in ["diff", "lo", "hi", "crosslo", "crosshi"]
                ]
                row.extend(
                    ["$%+.3f$" % a, f"$[{b:.3f},{c:.3f}]$", f"$[{d:.3f},{e:.3f}]$"]
                )
        rows.append(row)
    table("crossrows", rows)


def structure():
    vals = load("edge-scores.csv")
    counts = load("corrected-events.csv") + load("tails.csv")

    def avg(data, k, m, d, v=None, side=None):
        a = [
            float(r[k])
            for r in data
            if r["model"] == m
            and int(r["day"]) == d
            and r.get("grid") == v
            and r.get("side") == side
        ]
        assert len(a) > 0
        return np.mean(a)

    rows = []
    for m in ["BC", "DH5BC"]:
        rows.append(
            [labels.get(m, m)]
            + [f"{avg(vals, 'rmse', m, d, 'F'):.4f}" for d in (1, 5, 10)]
        )
    table("extraFine", rows)
    rows = []
    for d in (1, 3, 5, 7, 10):
        if rows:
            rows.append(r"\midrule")
        for m in ["Mean", "Simplex", "D", "DH5", "BC", "DH5BC"]:
            rows.append(
                [str(d), labels.get(m, m)]
                + [
                    f"{avg(counts, k, m, d, side=side):.3f}"
                    for side in ["cold", "hot"]
                    for k in ["csi", "pod", "far", "conditional_rmse"]
                ]
            )
    table("allEvents", rows)
    rows = []
    for v in "TF":
        for d in [1, 3, 5, 7, 10] if v == "T" else [1, 5, 10]:
            row = [v, str(d)]
            for k in ["edge_ratio", "edge_error"]:
                row.extend(
                    [
                        f"{avg(vals, k, m, d, v):.4f}"
                        for m in ["Simplex", "BC", "DH5", "DH5BC"]
                    ]
                )
            rows.append(row)
    table("edgerows", rows)
    raw = np.load(OUT / "edges-F.npz")
    w = weights((154,), 14)
    stats = []
    for d in (1, 5, 10):
        for m, n in [("BC", "Simplex"), ("DH5BC", "BC")]:
            x, y = [raw[k + str(d)] for k in (m, n)]
            lo, hi = np.percentile(
                np.sqrt(w @ x.T).mean(1) - np.sqrt(w @ y.T).mean(1), [2.5, 97.5]
            )
            stats.append(
                dict(
                    day=d,
                    model=m,
                    base=n,
                    diff=np.sqrt(x.mean(1)).mean() - np.sqrt(y.mean(1)).mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    write("fine-correction.csv", stats)


if __name__ == "__main__":
    if "pack" in sys.argv:
        pack()
        sys.exit(0)
    analyze()
    structure()
