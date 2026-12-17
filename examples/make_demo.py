"""Build the demo: a notebook whose data file grew after the notebook was last run.

    python examples/make_demo.py

writes ``deliveries.csv`` with 120 rows, runs the notebook on it, types the
printed numbers into the prose, and then appends 30 more rows to the file. The
notebook that is left has prose and stored outputs that agree with each other
and no longer agree with what the code prints.
"""

from __future__ import annotations

import csv
import random
import re
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).parent

LOAD = """\
import csv
import random
import statistics

with open("deliveries.csv") as handle:
    minutes = [float(row["minutes"]) for row in csv.DictReader(handle)]

print("deliveries:", len(minutes))
print("mean:", round(statistics.mean(minutes), 3))
print("median:", statistics.median(minutes))"""
LATE = "late = sum(m > 45 for m in minutes) / len(minutes)\nlate"
FIRST = 'print("mean of the first 50:", round(statistics.mean(minutes[:50]), 2))'
SAMPLE = (
    "sample = random.sample(minutes, 20)\n"
    'print("mean of a random sample of 20:", round(statistics.mean(sample), 2))'
)

CELLS = [
    ("md", "# Delivery times\n\nHow long do deliveries take?"),
    ("code", LOAD),
    (
        "md",
        "The file has {n} deliveries. The mean is {mean:.1f} minutes and the median "
        "is {median} minutes.",
    ),
    ("code", LATE),
    ("md", "About {late:.1%} of the deliveries took longer than 45 minutes."),
    ("code", FIRST),
    ("md", "The first 50 deliveries averaged {first} minutes."),
    ("code", SAMPLE),
    ("md", "A random sample of 20 deliveries had a mean of {sample} minutes."),
]
CAPTURE = {
    1: r"deliveries: (?P<n>\d+)\nmean: (?P<mean>[\d.]+)\nmedian: (?P<median>[\d.]+)",
    3: r"(?P<late>[\d.]+)",
    5: r"first 50: (?P<first>[\d.]+)",
    7: r"of 20: (?P<sample>[\d.]+)",
}


def write_rows(count: int) -> None:
    rng = random.Random(3)
    rows = [round(rng.lognormvariate(3.4, 0.35), 1) for _ in range(count)]
    with open(HERE / "deliveries.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["minutes"])
        writer.writerows([row] for row in rows)


def output_text(cell) -> str:
    parts = []
    for output in cell.outputs:
        parts.append(output.get("text") or output.get("data", {}).get("text/plain", ""))
    return "".join(parts)


def main() -> None:
    write_rows(120)
    nb = new_notebook(
        cells=[
            new_code_cell(text) if kind == "code" else new_markdown_cell(text)
            for kind, text in CELLS
        ]
    )
    nb.metadata["kernelspec"] = {"name": "python3", "language": "python"}
    with tempfile.TemporaryFile() as log:
        NotebookClient(
            nb, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}
        ).execute(stderr=log)

    values: dict[str, float | int] = {}
    for position, pattern in CAPTURE.items():
        found = re.search(pattern, output_text(nb.cells[position]))
        assert found, position
        for name, text in found.groupdict().items():
            values[name] = int(text) if text.isdigit() else float(text)
    for position, cell in enumerate(nb.cells):
        cell.id = f"deliveries-{position + 1:02d}"
        if cell.cell_type == "markdown":
            cell.source = cell.source.format(**values)
    nbformat.write(nb, HERE / "deliveries.ipynb")
    write_rows(150)


if __name__ == "__main__":
    main()
