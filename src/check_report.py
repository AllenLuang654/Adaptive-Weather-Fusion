"""Audit the expanded report from its archived issue-level losses alone."""

from datetime import date, timedelta
from math import isclose

import numpy as np

from summary import OUT, load


def close(x, y):
    assert isclose(float(x), float(y), abs_tol=1e-11, rel_tol=1e-11), (x, y)


def audit():
    fits = set()
    for run in ["T", "Z", "forward", "factorial"]:
        for row in load(run + "-training.csv"):
            model = row.get("model") or (row["window"], row["delay"])
            key = (row["var"], row["day"], row.get("fold", "2"), model, row["seed"])
            assert key not in fits
            fits.add(key)
    assert len(fits) == 930
    folds = [(0, 122), (122, 244), (244, 398), (0, 398)]
    raw = dict(np.load(OUT / "forward.npz"))
    values = {}
    for row in load("forward-scores.csv"):
        var, day, fold, model = (row[k] for k in ("var", "day", "fold", "model"))
        a, b = folds[int(fold)]
        mse = raw[f"{var}_{day}_{model}"]
        assert mse.shape[1] == 398 and int(row["n"]) == b - a
        assert (mse >= 0).all() and np.isfinite(mse).all()
        score = sum(np.sqrt(np.mean(seed[a:b])) for seed in mse) / len(mse)
        close(score, row["rmse"])
        values[var, day, fold, model] = score
    assert len(values) == 400
    primary = set()
    for row in load("forward-ci.csv"):
        var, day, fold = (row[k] for k in ("var", "day", "fold"))
        delta = (
            values[var, day, fold, row["method"]]
            - values[var, day, fold, row["reference"]]
        )
        close(delta, row["diff"])
        assert float(row["lo"]) <= float(row["hi"])
        if row["simlo"]:
            assert (fold, row["block"], row["method"], row["reference"]) == (
                "3",
                "14",
                "DH5",
                "D",
            )
            close(delta, (float(row["simlo"]) + float(row["simhi"])) / 2)
            primary.add((var, day))
    assert len(primary) == 10
    fact = dict(np.load(OUT / "factorial.npz"))
    cells = set()
    for row in load("factorial-scores.csv"):
        prefix = row["var"] + "_" + row["day"] + "_"
        key = prefix + "W" + row["window"] + "L" + row["delay"]
        cells.add(key)
        score, base = (np.sqrt(fact[m].mean(1)).mean() for m in [key, prefix + "D"])
        close(score, row["rmse"])
        close(base, row["baseline"])
        close(score - base, row["diff"])
        close((score - base) * 100 / base, row["pct"])
    assert len(cells) == 160
    days = load("daily.csv")
    assert len(days) == 199
    wins = 0
    for i, row in enumerate(days):
        assert row["date"] == str(date(2020, 6, 1) + timedelta(days=i))
        dh, d = (
            np.sqrt(raw["T_5_" + m][:, 2 * i : 2 * i + 2].mean(1)).mean()
            for m in ("DH5", "D")
        )
        close(1000 * (dh - d), row["dh5_minus_d_mK"])
        wins += int(dh < d)
    print(
        f"Verified {len(fits)} fits, {len(values)} scores, {len(primary)} simultaneous intervals, {len(cells)} sensitivity cells and {wins}/{len(days)} improved days."
    )


if __name__ == "__main__":
    audit()
