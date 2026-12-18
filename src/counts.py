"""Produce one count per lead and event regardless of forecasting method."""

import csv
from pathlib import Path

counts = {}
with open("results/tails.csv", newline="") as f:
    for r in csv.DictReader(f):
        key = (int(r["day"]), r["side"])
        n = float(r["count"])
        assert n.is_integer()
        assert counts.setdefault(key, int(n)) == n
assert len(counts) == 10
Path("results/counts.tsv").write_text(
    "day\tevent\tcell_times\n"
    + "".join(f"{d}\t{side}\t{counts[d, side]}\n" for d, side in sorted(counts))
)
