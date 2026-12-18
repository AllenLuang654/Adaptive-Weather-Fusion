"""Align WB2 by UTC initialization, pressure and valid time."""

import sys
from functools import lru_cache

import numpy as np

from fetch import decode, fine, get, leads, meta, root


@lru_cache(None)
def metadata(i, res):
    return meta(i, res)


def block(i, k, ids, res):
    a = metadata(i, res)[k + "/.zarray"]
    return decode(get(i, k + "/" + ".".join(map(str, ids)), res), a)


def axis(i, k, res):
    a = metadata(i, res)[k + "/.zarray"]
    return np.concatenate(
        [
            block(i, k, [j], res)
            for j in range((a["shape"][0] - 1) // a["chunks"][0] + 1)
        ]
    )[: a["shape"][0]]


def index(i, res):
    origin = metadata(i, res)["time/.zattrs"]["units"].split("since ")[1]
    dates = np.datetime64(origin, "h") + axis(i, "time", res).astype("timedelta64[h]")
    np.testing.assert_array_equal(
        np.diff(dates), np.timedelta64(6 if i == 3 else 12, "h")
    )
    start = int(np.where(dates == np.datetime64("2020-01-01"))[0][0])
    assert start == [92, 0, 1460, 89116 if res == fine else 89120][i]
    return start


def era(var, res, j0, j1):
    k = metadata(3, res)[var + "/.zarray"]["chunks"][0]
    level = (
        np.where(axis(3, "level", res) == 500)[0][0] if var == "geopotential" else None
    )
    out = []
    for n in range(j0 // k, (j1 - 1) // k + 1):
        a = block(3, var, [n] + ([0] if level is not None else []) + [0, 0], res)
        out.append(a[:, level].copy() if level is not None else a)
    return np.concatenate(out)[j0 % k : j0 % k + j1 - j0]


def build(v):
    var = "geopotential" if v == "Z" else "2m_temperature"
    res = fine if v == "F" else "64x32"
    days = [1, 5, 10] if v == "F" else leads
    first = 480 if v == "F" else 0
    lat, lon = [axis(3, k, res) for k in ["latitude", "longitude"]]
    j = index(3, res)
    truth = era(var, res, j + 2 * first + 4, j + 2 * 702 + 40)
    data = np.empty((len(days), 702 - first, len(lon), len(lat), 4), np.float32)
    for n, d in enumerate(days):
        data[n, ..., 3] = truth[4 * d - 4 : 4 * d - 4 + (702 - first) * 2 : 2]
    for i in range(3):
        for name, target in [("latitude", lat), ("longitude", lon)]:
            np.testing.assert_allclose(axis(i, name, res), target, atol=1e-6)
        start = index(i, res)
        delta = axis(i, "prediction_timedelta", res)
        assert all(delta[4 * d - 1] == 24 * d for d in days)
        k, lead_chunk = metadata(i, res)[var + "/.zarray"]["chunks"][:2]
        height = int(np.where(axis(i, "level", res) == 500)[0][0]) if v == "Z" else None
        for t in range(first, 702, k):
            assert (t + start) % k == 0
            cache = {}
            for n, d in enumerate(days):
                q, r = divmod(4 * d - 1, lead_chunk)
                if q not in cache:
                    cache[q] = block(
                        i,
                        var,
                        [(t + start) // k, q] + ([0] if v == "Z" else []) + [0, 0],
                        res,
                    )
                x = cache[q][:, r]
                if v == "Z":
                    x = x[:, height]
                data[n, t - first : t - first + k, :, :, i] = x[: min(k, 702 - t)]
    print(
        v,
        data.shape,
        data.min(),
        data.max(),
        np.std(data[0, ..., :3] - data[0, ..., 3:], axis=(0, 1, 2)),
        flush=True,
    )
    assert np.isfinite(data).all()
    assert (
        (data.min() > 35000 and data.max() < 65000)
        if v == "Z"
        else (data.min() > 170 and data.max() < 350)
    )
    np.savez(root / (v + ".npz"), data=data, lon=lon, lat=lat, days=days, first=first)


def climate():
    res = "64x32"
    start = np.datetime64("1991-01-01")
    end = np.datetime64("2020-01-01")
    dates = np.arange(start, end, np.timedelta64(12, "h"), dtype="datetime64[h]")
    m = (dates.astype("datetime64[M]").astype(int) % 12) * 2 + np.arange(len(dates)) % 2
    a = era(
        "2m_temperature",
        res,
        (start - np.datetime64("1959-01-01")).astype(int) * 4,
        index(3, res),
    )[::2]
    assert len(a) == len(m) and np.isfinite(a).all()
    quantiles = np.stack(
        [np.quantile(a[m == k], [0.05, 0.95], axis=0) for k in range(24)]
    )
    np.save(root / "climate.npy", quantiles)


if __name__ == "__main__":
    for v in sys.argv[1:]:
        if v == "climate":
            climate()
        else:
            build(v)
