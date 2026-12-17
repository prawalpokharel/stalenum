"""Build the fixture notebooks and the list of what each prose number should be judged as.

Run from the repository root with the exec extra installed:

    python tests/fixtures/build.py

The notebooks and ``expected.json`` it writes are committed, so the tests never run it.

Each number in the prose that the tool should look at is written as ``[[kind:number]]``:

    [[stale:4.97]]      planted: the stored output said this, a fresh run says something else
    [[ok:200]]          agrees with the stored output and with a fresh run
    [[none:45]]         agrees with no output, so it must be left alone
    [[unchecked:365]]   matched a cell that fails when re-run

The marks are removed from the notebook and recorded in ``expected.json``. The tests then
require the tool to judge every number exactly as marked.

A code cell gets its stored output in one of three ways: by running its source (an
up-to-date cell), by running an older source given as ``was`` (the code was edited after
the last run), or from text given as ``stdout`` (written by hand, for exact control).
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

HERE = Path(__file__).parent
MARK = re.compile(r"\[\[(stale|ok|none|unchecked):(.+?)\]\]")


def md(text: str, tags: list[str] | None = None) -> dict:
    return {"kind": "markdown", "text": text, "tags": tags or []}


def code(
    source: str,
    *,
    was: str | None = None,
    stdout: str | None = None,
    capture: str | None = None,
    tags: list[str] | None = None,
) -> dict:
    return {
        "kind": "code",
        "source": source,
        "was": was,
        "stdout": stdout,
        "capture": capture,
        "tags": tags or [],
    }


def _text(outputs: list) -> str:
    parts = []
    for output in outputs:
        if output["output_type"] == "stream":
            parts.append(output["text"])
        elif "data" in output:
            parts.append(output["data"].get("text/plain", ""))
    return "".join(parts)


def _number(text: str) -> int | float:
    return int(text) if re.fullmatch(r"-?\d+", text) else float(text)


def build(stem: str, spec: list[dict]) -> list[dict]:
    """Write ``<stem>.ipynb`` and return what its prose numbers should be judged as."""
    then = new_notebook()
    for cell in spec:
        if cell["kind"] == "code":
            then.cells.append(new_code_cell(cell["was"] or cell["source"]))
        else:
            then.cells.append(new_markdown_cell(""))
    with tempfile.TemporaryDirectory() as scratch, tempfile.TemporaryFile() as log:
        NotebookClient(
            then,
            kernel_name="python3",
            allow_errors=True,
            resources={"metadata": {"path": scratch}},
        ).execute(stderr=log)

    values: dict[str, int | float] = {}
    cells = []
    expected = []
    for position, (cell, ran) in enumerate(zip(spec, then.cells, strict=True)):
        if cell["kind"] == "code":
            if cell["stdout"] is not None:
                outputs = [new_output("stream", name="stdout", text=cell["stdout"])]
            else:
                outputs = list(ran.outputs)
                for output in outputs:
                    if output["output_type"] == "error":
                        output["traceback"] = [f"{output['ename']}: {output['evalue']}"]
            if cell["capture"]:
                found = re.search(cell["capture"], _text(outputs), re.M)
                assert found, f"{stem}: nothing captured from cell {position + 1}"
                values.update({k: _number(v) for k, v in found.groupdict().items()})
            new = new_code_cell(cell["source"], outputs=outputs)
            new.execution_count = ran.execution_count
        else:
            text = cell["text"].format(**values)
            for kind, number in MARK.findall(text):
                expected.append({"cell": position + 1, "prose": number, "expect": kind})
            new = new_markdown_cell(MARK.sub(r"\2", text))
        new.id = f"{stem}-{position + 1:02d}"
        if cell["tags"]:
            new.metadata["tags"] = cell["tags"]
        cells.append(new)

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.write(nb, HERE / f"{stem}.ipynb")
    return expected


SEEDED = [
    md("# Seeded simulation\n\nEvery cell is seeded, so a fresh run prints the same numbers."),
    code(
        "import random\n"
        "import statistics\n"
        "\n"
        "random.seed(20)\n"
        "heights = [random.gauss(170, 8) for _ in range(1200)]\n"
        'print("n:", len(heights))\n'
        'print("mean:", round(statistics.mean(heights), 4))\n'
        'print("sd:", round(statistics.stdev(heights), 4))',
        capture=r"n: (?P<n>\d+)\nmean: (?P<mean>[\d.]+)\nsd: (?P<sd>[\d.]+)",
    ),
    md(
        "The sample has [[ok:{n:,}]] heights with a mean of [[ok:{mean:.1f}]] cm and a standard "
        "deviation of [[ok:{sd:.2f}]] cm."
    ),
    code("tall = sum(h > 180 for h in heights) / len(heights)\ntall", capture=r"(?P<tall>[\d.]+)"),
    md(
        "About [[ok:{tall:.1%}]] of the sample is taller than [[none:180]] cm. "
        "A common rule of thumb puts the figure near [[none:10%]]."
    ),
    code(
        "variance_of_mean = statistics.variance(heights) / len(heights) / 1e4\n"
        'print(f"variance of the mean in square metres: {variance_of_mean:.4e}")',
        capture=r"metres: (?P<var>[\d.e+-]+)",
    ),
    md("In square metres the variance of the mean is [[ok:{var:.1e}]]."),
    code(
        "for point in (25, 50, 75):\n"
        "    cut = statistics.quantiles(heights, n=100)[point - 1]\n"
        '    print(f"percentile {point}: {cut:7.2f}")',
        capture=r"percentile 50:\s+(?P<median>[\d.]+)",
    ),
    md("The median height is [[ok:{median:.2f}]] cm."),
]

EDITED = [
    md("# Code edited after the last run\n\nThe first cell now simulates more customers."),
    code(
        "import random\n"
        "import statistics\n"
        "\n"
        "random.seed(3)\n"
        "customers = 500\n"
        "baskets = [random.lognormvariate(3, 0.5) for _ in range(customers)]\n"
        'print("customers:", customers)\n'
        'print("average basket:", round(statistics.mean(baskets), 2))\n'
        'print("smallest basket:", round(min(baskets), 3))',
        was="import random\n"
        "import statistics\n"
        "\n"
        "random.seed(3)\n"
        "customers = 200\n"
        "baskets = [random.lognormvariate(3, 0.5) for _ in range(customers)]\n"
        'print("customers:", customers)\n'
        'print("average basket:", round(statistics.mean(baskets), 2))\n'
        'print("smallest basket:", round(min(baskets), 3))',
        capture=r"customers: (?P<customers>\d+)\naverage basket: (?P<avg>[\d.]+)\n"
        r"smallest basket: (?P<smallest>[\d.]+)",
    ),
    md(
        "We simulate [[stale:{customers}]] customers. The average basket is "
        "[[stale:{avg:.2f}]] euros and the smallest one [[stale:{smallest:.2f}]] euros."
    ),
    code(
        "prices = random.Random(8)\n"
        "catalogue = [round(prices.uniform(1, 40), 2) for _ in range(51)]\n"
        'print("median price:", statistics.median(catalogue))',
        capture=r"median price: (?P<median>[\d.]+)",
    ),
    md("The median price in the catalogue is [[ok:{median}]] euros."),
    code(
        "share = sum(b > 30 for b in baskets) / len(baskets)\n"
        'print(f"baskets over the limit: {share:.4f}")',
        capture=r"limit: (?P<share>[\d.]+)",
    ),
    md("[[stale:{share:.1%}]] of the baskets are above [[none:30]] euros."),
]

UNSEEDED = [
    md("# Seeded and unseeded cells\n\nThe population is seeded. The samples are not."),
    code(
        "import random\n"
        "import statistics\n"
        "\n"
        "rng = random.Random(1)\n"
        "population = [rng.randrange(1_000_000, 10_000_000) for _ in range(400)]\n"
        'print("population size:", len(population))\n'
        'print("population mean:", round(statistics.mean(population)))',
        capture=r"size: (?P<size>\d+)\npopulation mean: (?P<mean>\d+)",
    ),
    md("The population has [[ok:{size}]] values with a mean of [[ok:{mean:,}]]."),
    code(
        "sample = random.sample(population, 25)\n"
        'print("sample of", len(sample), "values, mean:", round(statistics.mean(sample)))',
        capture=r"sample of (?P<k>\d+) values, mean: (?P<smean>\d+)",
    ),
    md(
        "A random sample of [[ok:{k}]] values has a mean of [[stale:{smean:,}]], "
        "not far from the population mean of [[ok:{mean:,}]]."
    ),
    code(
        "above = sum(value > statistics.median(population) for value in random.sample(population, 60))\n"
        'print("values above the population median:", above * 1000 + random.randrange(1000))'
    ),
    md(
        "Roughly half of a sample lies above the population median. The exact count "
        "changes on every run, so the text does not quote it."
    ),
]

ROUNDING = [
    md("# Rounding\n\nThe stored outputs of this notebook were written by hand."),
    code("print(14.6352)", stdout="14.635\n"),
    md("More digits of the same value: the test error is [[ok:14.63]]."),
    code("print(0.125)"),
    md("Half way: rounded up it is [[ok:0.13]], rounded to even it is [[ok:0.12]]."),
    code("print(0.5, 82.0)"),
    md("Trailing zeros: [[ok:0.50]] and [[ok:82.00]]."),
    code("print(9 / 62)"),
    md("As a percentage: [[ok:14.5%]] of the customers, or [[ok:14.52]] percent."),
    code('print(9974)\nprint(f"{{1174:,}}")'.replace("{{", "{").replace("}}", "}")),
    md("Thousands separators: [[ok:9,974]] loans in one table and [[ok:1174]] rows in the other."),
    code("print(3.2468e-05)"),
    md(
        "Scientific notation: [[ok:3.2e-5]], or [[ok:3.25 × 10^-5]], "
        "or $[[ok:3.247 \\times 10^{{-5}}]]$."
    ),
    code("print(-37.691)"),
    md("Sign left out: a drop of [[ok:37.69]] dollars, a change of [[ok:-37.7]]."),
    code("print(0.4551)", stdout="0.4549\n"),
    md("Across a rounding boundary: the share is [[stale:0.45]]."),
    code("print(0.72)", stdout="0.71\n"),
    md("Last digit moved: the correlation is [[stale:0.71]]."),
    code("print(27.481)", stdout="27.489\n"),
    md("Cut off, and still inside: [[ok:27.48]]."),
    code("print(61.392)", stdout="61.379\n"),
    md("Cut off, and moved out: [[stale:61.37]]."),
]

TABLES = [
    md("# Tables\n\nOne HTML table whose data changed, and one text table that gained a row."),
    code(
        "from IPython.display import HTML\n"
        "\n"
        'scores = {"north": [71.5, 68.25, 80.0], "south": [64.0, 62.5, 77.75]}\n'
        'rows = "".join(\n'
        '    f"<tr><th>{name}</th><td>{len(v)}</td><td>{sum(v) / len(v):.2f}</td><td>{max(v)}</td></tr>"\n'
        "    for name, v in scores.items()\n"
        ")\n"
        'HTML(f"<table><tr><th>region</th><th>n</th><th>mean</th><th>best</th></tr>{rows}</table>")',
        was="from IPython.display import HTML\n"
        "\n"
        'scores = {"north": [71.5, 68.25, 80.0], "south": [64.0, 59.5, 77.75]}\n'
        'rows = "".join(\n'
        '    f"<tr><th>{name}</th><td>{len(v)}</td><td>{sum(v) / len(v):.2f}</td><td>{max(v)}</td></tr>"\n'
        "    for name, v in scores.items()\n"
        ")\n"
        'HTML(f"<table><tr><th>region</th><th>n</th><th>mean</th><th>best</th></tr>{rows}</table>")',
    ),
    md(
        "The north region averages [[ok:73.25]] and the south [[stale:67.08]]. "
        "The best score in the south is [[ok:77.75]]."
    ),
    code(
        'stock = {"apples": 1250, "pears": 310, "plums": 4075}\n'
        "print(f\"{'item':<10}{'count':>8}\")\n"
        "for item, count in stock.items():\n"
        '    print(f"{item:<10}{count:>8}")\n'
        "print(f\"{'total':<10}{sum(stock.values()):>8}\")",
        was='stock = {"apples": 1250, "plums": 4020}\n'
        "print(f\"{'item':<10}{'count':>8}\")\n"
        "for item, count in stock.items():\n"
        '    print(f"{item:<10}{count:>8}")\n'
        "print(f\"{'total':<10}{sum(stock.values()):>8}\")",
    ),
    md(
        "We hold [[ok:1250]] apples and [[stale:4020]] plums, "
        "[[stale:5,270]] pieces of fruit in all."
    ),
]

ERRORS = [
    md("# A cell that fails when re-run\n\nThe second code cell reads a file that is gone."),
    code('values = [4.25, 3.75, 5.5]\nprint("mean:", sum(values) / len(values))'),
    md("The mean is [[ok:4.50]]."),
    code(
        'with open("measurements-that-were-moved.csv") as handle:\n'
        "    rows = handle.read().splitlines()\n"
        'print("rows:", len(rows))',
        stdout="rows: 365\n",
    ),
    md("The file has [[unchecked:365]] rows."),
    code('int("12.5")', tags=["raises-exception"]),
    md("The cell above is expected to fail, and says so with a tag."),
]

IGNORED = [
    md("# Switching the check off\n\nThe stored output below is out of date on purpose."),
    code("print(41.7)", stdout="38.2\n"),
    md(
        "Checked: [[stale:38.2]].\n"
        "\n"
        "Left alone, same line: 38.2 <!-- stalenum: ignore -->\n"
        "\n"
        "<!-- stalenum: ignore -->\n"
        "Left alone, next line: 38.2\n"
        "\n"
        "<!-- stalenum: off -->\n"
        "Left alone, inside a region: 38.2\n"
        "\n"
        "Still inside: 38.2\n"
        "<!-- stalenum: on -->\n"
        "\n"
        "Checked again: [[stale:38.2]]."
    ),
    md("<!-- stalenum: ignore-cell -->\nThis whole cell quotes 38.2 and is left alone."),
    md("A tagged cell that quotes 38.2 and is left alone.", tags=["stalenum-ignore"]),
    code("print(77.7)", stdout="55.5\n", tags=["stalenum-ignore"]),
    md("The tagged code cell above is not used as a source, so [[none:55.5]] has none."),
]

NOTEBOOKS = {
    "seeded": SEEDED,
    "edited": EDITED,
    "unseeded": UNSEEDED,
    "rounding": ROUNDING,
    "tables": TABLES,
    "errors": ERRORS,
    "ignored": IGNORED,
}


def main() -> None:
    expected = {f"{stem}.ipynb": build(stem, spec) for stem, spec in NOTEBOOKS.items()}
    (HERE / "expected.json").write_text(json.dumps(expected, indent=1) + "\n", encoding="utf-8")
    for name, marks in expected.items():
        kinds = [mark["expect"] for mark in marks]
        print(f"{name}: {len(marks)} numbers, {kinds.count('stale')} planted stale")


if __name__ == "__main__":
    main()
