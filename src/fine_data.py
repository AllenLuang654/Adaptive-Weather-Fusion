"""Extend the existing day-five 1.5 degree temperature archive to Jan 1."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fetch import fine, get, root
from prepare import axis, block, era, index, metadata


def build():
    var = "2m_temperature"
    old = np.load(root / "F.npz")
    assert old["days"][1] == 5 and int(old["first"]) == 480
    out = np.empty((702, 240, 121, 4), dtype="f4")
    out[480:] = old["data"][1]
    tasks = []
    for i in range(3):
        start = index(i, fine)
        c = metadata(i, fine)[var + "/.zarray"]["chunks"]
        assert c[0] == 1 and axis(i, "prediction_timedelta", fine)[19] == 120
        for t in range(481):
            tasks.append((i, t, [start + t, 19 // c[1], 0, 0], 19 % c[1]))

    def load(task):
        i, t, ids, r = task
        return i, t, block(i, var, ids, fine)[0, r].copy()

    with ThreadPoolExecutor(10) as pool:
        for k, (i, t, v) in enumerate(pool.map(load, tasks)):
            if t == 480:
                np.testing.assert_array_equal(v, out[t, :, :, i])
            out[t, :, :, i] = v
            if k % 100 == 0:
                print(k, len(tasks), flush=True)
    start = index(3, fine) + 20
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(
                lambda j: get(3, f"{var}/{j}.0.0", fine),
                range(start // 8, (start + 960) // 8 + 1),
            )
        )
    truth = era(var, fine, start, start + 961)[::2]
    np.testing.assert_array_equal(truth[-1], out[480, :, :, 3])
    out[:480, :, :, 3] = truth[:-1]
    assert np.isfinite(out).all() and out.min() > 170 and out.max() < 350
    np.save(root / "fine5.npy", out)
    print("Fine grid ready", out.shape, flush=True)


if __name__ == "__main__":
    build()
