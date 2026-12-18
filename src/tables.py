from plots import C, E, S, days, dest, names, val


def table(file, rows):
    (dest / (file + ".tex")).write_text(
        "".join(
            " & ".join(row) + r" \\" + "\n" if isinstance(row, list) else row + "\n"
            for row in rows
        )
    )


def fmt(x, n):
    return f"{float(x):.{n}f}"


def main():
    rows = []
    for m in names:
        if m in ["Mean", "CNN", "DH1", "Fixed1"]:
            rows.append(r"\midrule")
        rows.append(
            [m] + [fmt(x, 4 if v == "T" else 2) for v in "TZ" for x in val(v, m)]
        )
    table("mainrows", rows)
    table(
        "finerows",
        [
            [m] + [fmt(x, 4) for x in val("F", m, ds=[1, 5, 10])]
            for m in names
            if ("F", 1, m) in S
        ],
    )
    rows = []
    for d in days:
        for m in ["Mean", "Simplex", "D", "DH5"]:
            rows.append(
                [str(d), m]
                + [
                    fmt(E[d, m, side][k], 3)
                    for side in ["cold", "hot"]
                    for k in ["csi", "pod", "far", "conditional_rmse"]
                ]
            )
        if d != 10:
            rows.append(r"\midrule")
    table("eventrows", rows)
    rows = []
    for v, ds in [("T", days), ("Z", days), ("F", [1, 5, 10])]:
        if v != "T":
            rows.append(r"\midrule")
        for d in ds:
            row = [v, str(d)]
            for m, n in [("DH5", "D"), ("DH5", "Simplex"), ("Fixed1", "Fixed10")]:
                r = C.get((v, d, m, n, 14))
                if r:
                    x, y, z = [
                        fmt(r[k], 5 if v != "Z" else 3) for k in ["diff", "lo", "hi"]
                    ]
                    row.extend(["$" + x + "$", "$[" + y + ", " + z + "]$"])
                else:
                    row.extend(["--", "--"])
            rows.append(row)
    table("cirows", rows)
    for v in ["T", "Z"]:
        rows = []
        for m in names:
            row = [m] + [
                fmt(x, 4 if v == "T" else 2)
                for k in ["mae", "bias"]
                for x in val(v, m, k)
            ]
            rows.append(row)
        table("errors" + v, rows)
    rows = []
    for m in ["Geo", "D", "H", "DH1", "DH5", "DH10", "CNN", "Fixed1", "Fixed10"]:
        rows.append(
            [m]
            + [
                fmt(1000 * x if v == "T" else x, 3)
                for v in "TZ"
                for x in val(v, m, "seed_sd")
            ]
        )
    table("sdrows", rows)


if __name__ == "__main__":
    main()
