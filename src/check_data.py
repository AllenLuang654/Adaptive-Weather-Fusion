"""Compare packed data with single Zarr values selected by exact coordinate."""

import numpy as np

from prepare import axis, block, fine, metadata, root

for v in "TZF":
    z = np.load(root / (v + ".npz"))
    a = z["data"]
    res = fine if v == "F" else "64x32"
    var = "geopotential" if v == "Z" else "2m_temperature"
    for i in range(4):
        origin = metadata(i, res)["time/.zattrs"]["units"].split("since ")[1]
        dates = np.datetime64(origin, "h") + axis(i, "time", res).astype(
            "timedelta64[h]"
        )
        ch = np.array(metadata(i, res)[var + "/.zarray"]["chunks"])
        for t in [int(z["first"]), 548, 701]:
            for k, d in enumerate(z["days"]):
                date = np.datetime64("2020-01-01T00") + np.timedelta64(
                    t * 12 + (24 * int(d) if i == 3 else 0), "h"
                )
                x = [np.flatnonzero(dates == date).item()]
                if i != 3:
                    x.append(
                        np.flatnonzero(
                            axis(i, "prediction_timedelta", res) == 24 * d
                        ).item()
                    )
                if v == "Z":
                    x.append(np.flatnonzero(axis(i, "level", res) == 500).item())
                ids, inside = np.divmod(np.array(x), ch[: len(x)])
                raw = block(i, var, list(ids) + [0, 0], res)
                np.testing.assert_array_equal(
                    a[k, t - int(z["first"]), :, :, i], raw[tuple(inside)]
                )
    print(v, "coordinate checks passed")
