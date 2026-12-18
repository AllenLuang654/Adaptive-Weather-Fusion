import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

base = "https://storage.googleapis.com/weatherbench2/datasets/"
paths = [
    "graphcast/2020/date_range_2019-11-16_2021-02-01_12_hours-",
    "fuxi/2020-",
    "pangu/2018-2022_0012_",
    "era5/1959-2022-6h-",
]
root = Path(os.getenv("WB_CACHE", "data"))
root.mkdir(exist_ok=True, parents=True)
tls = threading.local()


def get(i, key, res="64x32"):
    if not hasattr(tls, "s"):
        tls.s = requests.Session()
    path = root / f"{res}_{i}_{key.replace('/', '_')}"
    if path.exists():
        return path.read_bytes()
    url = (
        base
        + paths[i]
        + res
        + "_equiangular"
        + ("_with_poles" if res == "240x121" else "")
        + "_conservative.zarr/"
        + key
    )
    for trial in range(6):
        try:
            r = tls.s.get(url, timeout=45)
            r.raise_for_status()
            path.write_bytes(r.content)
            return r.content
        except Exception:
            if trial == 5:
                raise
            time.sleep(1 + trial)


def meta(i, res="64x32"):
    m = json.loads(get(i, ".zmetadata", res))["metadata"]
    return m


def inspect(p):
    i, res = p
    m = meta(i, res)
    for k in [
        "time",
        "prediction_timedelta",
        "level",
        "2m_temperature",
        "geopotential",
    ]:
        if k + "/.zarray" in m:
            a = m[k + "/.zarray"]
            print(
                i,
                res,
                k,
                a["shape"],
                a["chunks"],
                m[k + "/.zattrs"]
                if k in ["time", "prediction_timedelta"]
                else m[k + "/.zattrs"]["_ARRAY_DIMENSIONS"],
                flush=True,
            )


if __name__ == "__main__" and "inspect" in sys.argv:
    with ThreadPoolExecutor(8) as pool:
        list(
            pool.map(inspect, [(i, r) for r in ["64x32", "240x121"] for i in range(4)])
        )

leads = [1, 3, 5, 7, 10]


def keys(i, var):
    starts = [
        92,
        0,
        1460,
        int((np.datetime64("2020-01-01") - np.datetime64("1959-01-01")).astype(int))
        * 4,
    ]
    k = starts[i]
    c = meta(i)[var + "/.zarray"]["chunks"]
    for j in range(k // c[0], (k + (701 if i != 3 else 1462)) // c[0] + 1):
        for h in [None] if i == 3 else sorted(set((d * 4 - 1) // c[1] for d in leads)):
            ids = [j] + ([] if h is None else [h])
            yield (i, var + "/" + ".".join(map(str, ids + [0] * (len(c) - len(ids)))))


def download():
    tasks = [
        (i, k + "/" + str(j))
        for i in range(4)
        for k in ("latitude", "longitude", "time", "level", "prediction_timedelta")
        if k + "/.zarray" in meta(i)
        for j in range(4 if i == 3 and k == "time" else 1)
    ]
    for var in ["2m_temperature", "geopotential"]:
        for i in [3, 0, 2, 1]:
            tasks.extend(keys(i, var))

    def fetchone(t):
        try:
            get(*t)
        except Exception as e:
            raise RuntimeError(f"Failed to retrieve {t}") from e

    with ThreadPoolExecutor(int(os.getenv("WORKERS", "16"))) as pool:
        for n, _ in enumerate(pool.map(fetchone, tasks)):
            if n % 100 == 0:
                print(n, len(tasks), time.ctime(), flush=True)


if __name__ == "__main__" and "download" in sys.argv:
    download()


def decode(blob, a):
    from numcodecs import Blosc

    raw = Blosc().decode(blob)
    return np.frombuffer(raw, dtype=a["dtype"]).reshape(a["chunks"])


def coord(i, k):
    a = meta(i)[k + "/.zarray"]
    return np.concatenate(
        [
            decode(get(i, k + "/" + str(j)), a)
            for j in range((a["shape"][0] - 1) // a["chunks"][0] + 1)
        ]
    )[: a["shape"][0]]


if __name__ == "__main__" and "coords" in sys.argv:
    for i in range(4):
        for k in ["time", "latitude", "longitude", "level"] + (
            ["prediction_timedelta"] if i < 3 else []
        ):
            x = coord(i, k)
            print(i, k, x[:4], x[-4:], np.unique(np.diff(x))[:8])

fine = "240x121"


def supp():
    hist = (
        int((np.datetime64("1991-01-01") - np.datetime64("1959-01-01")).astype(int)) * 4
    )
    tasks = [(3, "2m_temperature/%d.0.0" % j) for j in range(hist // 100, 892)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda t: get(*t), tasks))
    print("temperature climate ready", flush=True)
    for i in range(4):
        for k in ["time", "longitude", "latitude"] + (
            ["prediction_timedelta"] if i < 3 else []
        ):
            for j in range(4 if i == 3 and k == "time" else 1):
                get(i, k + "/" + str(j), fine)
    todo = set()
    for t in range(480, 702):
        for d in (1, 5, 10):
            for i, b in enumerate([92, 0, 1460]):
                c = meta(i, fine)["2m_temperature/.zarray"]["chunks"][1]
                todo.add((i, f"2m_temperature/{t + b}.{(4 * d - 1) // c}.0.0"))
            j = (89116 + 2 * t + 4 * d) // 8
            todo.add((3, f"2m_temperature/{j}.0.0"))

    def grab(t):
        try:
            get(*t, fine)
        except Exception as e:
            raise RuntimeError(f"Failed to retrieve {t}") from e

    with ThreadPoolExecutor(8) as pool:
        for j, _ in enumerate(pool.map(grab, sorted(todo))):
            if j % 40 == 0:
                print(j, len(todo), time.ctime(), flush=True)


if __name__ == "__main__" and "supp" in sys.argv:
    supp()
