"""Aggregate the fourth study with paired, within-period case and seed draws."""

import csv
import sys

import numpy as np

from revision_stats import weights
from study import OUT, root, write
from summary import load
from tables import table

sets = ["T1", "Z1", "T3", "Z3", "T5", "Z5", "F5"]
modes = [
    "BC",
    "Joint",
    "Space",
    "JointReg",
    "SpaceReg",
    "SpaceDecay",
    "SpaceScale",
    "JointCal",
    "Member",
    "MemberCal",
    "LocalSlow",
    "LocalFast",
    "Up",
    "Down",
]
pairs = [
    ("Space", "Joint"),
    ("SpaceReg", "JointReg"),
    ("SpaceReg", "Space"),
    ("SpaceScale", "Space"),
    ("SpaceDecay", "Space"),
    ("JointCal", "Joint"),
    ("Member", "Joint"),
    ("MemberCal", "JointCal"),
    ("MemberCal", "BC"),
    ("JointCal", "BC"),
    ("LocalFast", "LocalSlow"),
    ("LocalFast", "Joint"),
    ("Up", "Down"),
    ("Up", "Joint"),
    ("Up", "Space"),
    ("Joint", "BC"),
]


def pack():
    data = {}
    logs = []
    for tag in sets:
        parts = []
        for j in range(3):
            f = root / f"control-{tag}-{j}"
            parts.append(dict(np.load(f.with_suffix(".npz"))))
            if tag == "F5":
                parts[-1].update(dict(np.load(root / f"fine-base-{j}.npz")))
            with open(f.with_suffix(".csv")) as fh:
                logs.extend(csv.DictReader(fh))
        for m in parts[0]:
            data[tag + "_" + m] = np.concatenate([p[m] for p in parts], axis=1)
    assert len(logs) == 510
    write("control-fits.csv", logs)
    np.savez_compressed(OUT / "controls.npz", **data)


def summary():
    w = weights((122, 122, 154), 14)
    idx = np.random.default_rng(841).integers(5, size=(5000, 5))
    raw = dict(np.load(OUT / "controls.npz"))
    scores = []
    contrasts = []
    for tag in sets:
        tmp = {}
        for m in modes:
            key = tag + "_" + m
            if key not in raw:
                continue
            a = raw[key]
            assert (
                a.shape == (1 if m in ("BC", "Simplex") else 5, 398)
                and np.isfinite(a).all()
            )
            folds = np.split(a, [122, 244], axis=1)
            x = np.sqrt(a.mean(1))
            draws = np.sqrt(w @ a.T)
            crossed = np.take_along_axis(draws, idx, axis=1) if len(a) > 1 else draws
            s = dict(
                tag=tag,
                model=m,
                pooled=x.mean(),
                sd=x.std(ddof=1) if len(a) > 1 else "",
                **{
                    "p" + str(j): np.sqrt(part.mean(1)).mean()
                    for j, part in enumerate(folds)
                },
            )
            tmp[m] = s, draws.mean(1), crossed.mean(1)
            scores.append(s)
        for m, n in pairs:
            if m not in tmp or n not in tmp:
                continue
            p, weather, both = tmp[m]
            q, w0, b0 = tmp[n]
            period_ci = {}
            for j, (u, v) in enumerate(((0, 122), (122, 244), (244, 398))):

                def period(h):
                    obs = raw[tag + "_" + h][:, u:v]
                    b = np.sqrt(weights((v - u,), 14) @ obs.T)
                    return (
                        b if len(obs) == 1 else np.take_along_axis(b, idx, axis=1)
                    ).mean(1)

                lower, upper = np.percentile(period(m) - period(n), [2.5, 97.5])
                period_ci.update({f"p{j}_lo": lower, f"p{j}_hi": upper})
            diff = {k: p[k] - q[k] for k in ["pooled", "p0", "p1", "p2"]}
            l0, h0 = np.percentile(weather - w0, [2.5, 97.5])
            lo, hi = np.percentile(both - b0, [2.5, 97.5])
            contrasts.append(
                dict(
                    tag=tag,
                    model=m,
                    reference=n,
                    **diff,
                    weather_lo=l0,
                    weather_hi=h0,
                    lo=lo,
                    hi=hi,
                    **period_ci,
                )
            )
    write("control-scores.csv", scores)
    write("control-deltas.csv", contrasts)
    return scores, contrasts


def rows(scores, contrasts):
    score = {(r["tag"], r["model"]): r for r in scores}
    ci = {(r["tag"], r["model"], r["reference"]): r for r in contrasts}

    def fmt(tag, x):
        return format(x, ".3f" if tag.startswith("Z") else ".5f")

    def value(tag, m, k):
        return fmt(tag, score[tag, m][k]) if (tag, m) in score else "--"

    table("ctrlscores", [[m] + [value(t, m, "pooled") for t in sets] for m in modes])

    def comparison(t, m, n):
        if (t, m, n) not in ci:
            return ["--", "--"]
        scale = 1 if t.startswith("Z") else 1000
        r = ci[t, m, n]
        a, b, c = [scale * r[k] for k in ["pooled", "lo", "hi"]]
        return ["$%+.3f$" % a, "$[%.3f,%.3f]$" % (b, c)]

    table(
        "ctrldeltas",
        [
            [m, n] + sum([comparison(t, m, n) for t in ("T5", "Z5", "F5")], [])
            for m, n in pairs
        ],
    )
    lines = []
    for t in sets:
        for m, n in pairs[:2]:
            if (t, m, n) in ci:
                r = ci[t, m, n]
                lines.append(
                    [t, m, n]
                    + [
                        "$%+.3f$" % (r[k] * (1 if t[0] == "Z" else 1000))
                        for k in ["p0", "p1", "p2"]
                    ]
                    + comparison(t, m, n)
                )
    table("ctrlfolds", lines)
    logs = load("control-fits.csv")
    assert (
        len(
            {tuple(r[k] for k in ["var", "day", "fold", "model", "seed"]) for r in logs}
        )
        == 510
    )
    diag = []
    lines = []
    for v in "TZ":
        for j in range(3):
            for m in [
                "Joint",
                "Space",
                "JointReg",
                "SpaceReg",
                "SpaceDecay",
                "SpaceScale",
            ]:
                sel = [
                    r
                    for r in logs
                    if r["var"] == v
                    and r["day"] == "5"
                    and int(r["fold"]) == j
                    and r["model"] == m
                ]
                assert len(sel) == 5
                row = {
                    k: np.mean([float(r[k]) for r in sel])
                    for k in ("var0", "sat0", "variance", "sat", "train", "valid")
                }
                row["test"] = score[v + "5", m]["p" + str(j)]
                diag.append(dict(var=v, period=j, model=m, **row))
                if m in ("Joint", "Space", "JointReg", "SpaceReg"):
                    lines.append(
                        [v, str(j + 1), m]
                        + [
                            format(row[k] * (100 if k in ("sat", "sat0") else 1), ".4f")
                            for k in ("var0", "sat0", "variance", "sat")
                        ]
                        + [fmt(v, row[k]) for k in ("train", "valid", "test")]
                    )
    table("ctrlprobes", lines)
    write("control-diagnostics.csv", diag)
    return ci


if __name__ == "__main__":
    if "pack" in sys.argv:
        pack()
    rows(*summary())
