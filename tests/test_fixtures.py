"""Every planted stale number is found, and no clean number is flagged.

``fixtures/expected.json`` lists how each number in the prose of the fixture
notebooks should be judged. It is written by ``fixtures/build.py`` from marks
in the notebook text. These tests run the notebooks in a real kernel.
"""

from __future__ import annotations

import json

import pytest

from conftest import FIXTURES, needs_kernel
from stalenum.check import check_notebook

EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
KIND = {"stale": "stale", "ok": "verified", "none": "untraceable", "unchecked": "unchecked"}
STORED_KIND = {"stale": "matched", "ok": "matched", "none": "untraceable", "unchecked": "matched"}

pytestmark = pytest.mark.kernel


def judged(result) -> list[tuple[int, str, str]]:
    return sorted((f.cell, f.prose, f.kind) for f in result.findings)


def wanted(name: str, table: dict[str, str]) -> list[tuple[int, str, str]]:
    return sorted((m["cell"], m["prose"], table[m["expect"]]) for m in EXPECTED[name])


def test_the_fixture_set_is_complete():
    assert sorted(EXPECTED) == sorted(path.name for path in FIXTURES.glob("*.ipynb"))
    planted = sum(m["expect"] == "stale" for marks in EXPECTED.values() for m in marks)
    clean = sum(m["expect"] != "stale" for marks in EXPECTED.values() for m in marks)
    assert planted == 13 and clean == 35


@needs_kernel
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_rerun_judges_every_number_as_planted(name):
    result = check_notebook(FIXTURES / name)
    assert result.failure is None
    assert judged(result) == wanted(name, KIND)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_stored_outputs_alone_anchor_the_same_numbers(name):
    result = check_notebook(FIXTURES / name, execute=False)
    assert result.failure is None
    assert judged(result) == wanted(name, STORED_KIND)
    assert result.drift == [] and result.errors == []


@needs_kernel
def test_seeded_notebook_has_no_drift():
    result = check_notebook(FIXTURES / "seeded.ipynb")
    assert result.drift == [] and result.errors == []
    assert result.kernel == "python3" and result.seconds is not None


@needs_kernel
def test_unseeded_cells_show_up_as_drift():
    result = check_notebook(FIXTURES / "unseeded.ipynb")
    assert [d.cell for d in result.drift] == [4, 6]


@needs_kernel
def test_table_drift_names_the_changed_cells_only():
    result = check_notebook(FIXTURES / "tables.ipynb")
    html, text = result.drift
    assert (html.cell, html.changed, html.numbers) == (2, 1, 6)
    assert html.examples == [("67.08", "68.08")]
    assert (text.cell, text.changed, text.unpaired_fresh) == (4, 2, 1)


@needs_kernel
def test_a_failing_cell_is_reported_once_and_expected_failures_are_not():
    result = check_notebook(FIXTURES / "errors.ipynb")
    assert [(e.cell, e.name) for e in result.errors] == [(4, "FileNotFoundError")]


@needs_kernel
def test_the_notebook_file_is_left_untouched():
    path = FIXTURES / "edited.ipynb"
    before = path.read_bytes()
    check_notebook(path)
    assert path.read_bytes() == before
