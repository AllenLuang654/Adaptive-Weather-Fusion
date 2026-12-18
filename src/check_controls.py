"""Verify the control aggregates with direct indexing of archived issue losses."""

import numpy as np

from study import OUT
from summary import load


def check():
    records = load("control-fits.csv") + load("thinned-fits.csv")
    assert len(records) == 550
    assert (
        len(
            {
                (i >= 510,)
                + tuple(r[k] for k in ("var", "day", "fold", "model", "seed"))
                for i, r in enumerate(records)
            }
        )
        == 550
    )
    assert {int(r["seed"]) for r in records} == {11, 29, 47, 71, 97}
    assert sum(r["var"] == "F" for r in records) == 60
    data = dict(np.load(OUT / "controls.npz"))
    previous = np.load(OUT / "spatial.npz")
    for v in "TZ":
        for m in ["Joint", "Space", "BC"]:
            np.testing.assert_allclose(data[v + "5_" + m], previous[v + m], rtol=3e-6)
    scores = load("control-scores.csv")
    for row in scores:
        y = data[row["tag"] + "_" + row["model"]]
        for k, start, end in [
            ("pooled", 0, 398),
            ("p0", 0, 122),
            ("p1", 122, 244),
            ("p2", 244, 398),
        ]:
            score = np.mean([np.sqrt(np.average(seed[start:end])) for seed in y])
            np.testing.assert_allclose(score, float(row[k]), rtol=1e-10)
    # Compute the resampled means from actual replicate indices, independently
    # of the frequency-matrix implementation used for the tables.
    rng = np.random.default_rng(266)
    chunks = []
    for start, n in [(0, 122), (122, 122), (244, 154)]:
        begins = rng.integers(0, n, (5000, (n + 13) // 14))
        chunks.append(
            start + ((begins[..., None] + np.arange(14)) % n).reshape(5000, -1)[:, :n]
        )
    indices = np.hstack(chunks)
    seeds = np.random.default_rng(841).integers(0, 5, (5000, 5))
    rep = {}
    for key, a in data.items():
        boot = np.stack([np.sqrt(seed[indices].mean(1)) for seed in a], axis=1)
        rep[key] = (
            np.take_along_axis(boot, seeds, axis=1).mean(1)
            if len(a) > 1
            else boot[:, 0]
        )
    deltas = load("control-deltas.csv")
    for r in deltas:
        x, y = [rep[r["tag"] + "_" + r[m]] for m in ("model", "reference")]
        np.testing.assert_allclose(
            np.quantile(x - y, [0.025, 0.975]),
            [float(r["lo"]), float(r["hi"])],
            atol=2e-11,
        )
    print(
        f"Verified {len(records)} training records, {len(scores)} scores and {len(deltas)} crossed intervals."
    )


if __name__ == "__main__":
    check()
