from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from conftest import notebook, notebook_dict, stream
from stalenum.baseline import (
    BaselineError,
    code_changed,
    edited_cells,
    load_baseline,
    map_outputs,
)
from stalenum.check import check_notebook
from stalenum.notebook import from_dict

git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def run_git(folder, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=folder,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    """A repository with one committed notebook whose prose quotes its output."""
    run_git(tmp_path, "init", "-q")
    path = tmp_path / "nb.ipynb"
    cells = (("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    path.write_text(json.dumps(notebook_dict(*cells)), encoding="utf-8")
    run_git(tmp_path, "add", "nb.ipynb")
    run_git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def rewrite(path, *cells):
    path.write_text(json.dumps(notebook_dict(*cells)), encoding="utf-8")


@git
def test_unchanged_since_the_commit_is_clean(repo):
    result = check_notebook(repo / "nb.ipynb", against="HEAD")
    assert result.mode == "baseline" and result.baseline == "HEAD"
    assert [f.kind for f in result.findings] == ["verified"]
    assert result.drift == []


@git
def test_output_changed_and_prose_left_behind(repo):
    rewrite(repo / "nb.ipynb", ("print(m)", stream("mean: 5.03\n")), "The mean is 4.97.")
    result = check_notebook(repo / "nb.ipynb", against="HEAD")
    (found,) = result.findings
    assert (found.kind, found.stored, found.fresh) == ("stale", "4.97", "5.03")
    assert [d.cell for d in result.drift] == [1]


@git
def test_output_and_prose_updated_together_is_clean(repo):
    rewrite(repo / "nb.ipynb", ("print(m)", stream("mean: 5.03\n")), "The mean is 5.03.")
    result = check_notebook(repo / "nb.ipynb", against="HEAD")
    (found,) = result.findings
    assert found.kind == "verified"
    assert found.note == "updated together with the output"


@git
def test_a_new_notebook_has_nothing_to_compare_with(repo):
    rewrite(repo / "new.ipynb", ("print(m)", stream("mean: 5.03\n")), "The mean is 5.03.")
    result = check_notebook(repo / "new.ipynb", against="HEAD")
    assert result.failure is None
    assert [f.kind for f in result.findings] == ["verified"]
    assert any("not present at HEAD" in note for note in result.notes)


@git
def test_an_unknown_revision_is_a_failure(repo):
    result = check_notebook(repo / "nb.ipynb", against="no-such-branch")
    assert result.failure


def test_a_baseline_file_that_is_not_a_notebook(tmp_path):
    bad = tmp_path / "bad.ipynb"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(BaselineError):
        load_baseline(tmp_path / "nb.ipynb", str(bad))


def test_cells_are_matched_by_id_when_one_is_inserted():
    old = notebook(("a", stream("1.5\n")), ("b", stream("2.5\n")))
    new = notebook(("a", stream("1.5\n")), ("fresh", stream("9.5\n")), ("b", stream("2.5\n")))
    new.cells[1].id, new.cells[2].id = "added", "c1"
    mapped = map_outputs(new, old)
    assert sorted(mapped) == [0, 2]
    assert mapped[2][0]["text"] == "2.5\n"


def test_cells_are_matched_by_source_without_ids():
    old = notebook(("a = 1", stream("1.5\n")), ("b = 2", stream("2.5\n")))
    new = notebook(
        ("a = 1", stream("1.5\n")), ("c = 3", stream("9.5\n")), ("b = 2", stream("2.5\n"))
    )
    for nb in (old, new):
        for cell in nb.cells:
            cell.id = None
    mapped = map_outputs(new, old)
    assert sorted(mapped) == [0, 2]
    assert mapped[2][0]["text"] == "2.5\n"


@git
def test_a_repository_without_commits_has_nothing_to_compare_with(tmp_path):
    run_git(tmp_path, "init", "-q")
    rewrite(tmp_path / "nb.ipynb", ("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    run_git(tmp_path, "add", "nb.ipynb")
    result = check_notebook(tmp_path / "nb.ipynb", against="HEAD")
    assert result.failure is None
    assert [f.kind for f in result.findings] == ["verified"]
    assert any("not present at HEAD" in note for note in result.notes)


@git
def test_a_new_notebook_is_recognised_whatever_language_git_speaks(repo, monkeypatch):
    for name in ("LANG", "LC_ALL", "LC_MESSAGES"):
        monkeypatch.setenv(name, "de_DE.UTF-8")
    monkeypatch.setenv("LANGUAGE", "de")
    rewrite(repo / "new.ipynb", ("print(m)", stream("mean: 5.03\n")), "The mean is 5.03.")
    run_git(repo, "add", "new.ipynb")
    result = check_notebook(repo / "new.ipynb", against="HEAD")
    assert result.failure is None
    assert any("not present at HEAD" in note for note in result.notes)


def test_git_is_asked_for_untranslated_output(tmp_path, monkeypatch):
    seen = []

    def fake_run(command, **kwargs):
        seen.append(kwargs["env"])
        return subprocess.CompletedProcess(command, 1, b"", b"")

    monkeypatch.setattr("stalenum.baseline.subprocess.run", fake_run)
    with pytest.raises(BaselineError, match="not in a git repository"):
        load_baseline(tmp_path / "nb.ipynb", "HEAD")
    assert seen and all(env["LC_ALL"] == "C" and env["LANGUAGE"] == "C" for env in seen)


@git
def test_outside_a_repository_the_failure_says_so(tmp_path):
    rewrite(tmp_path / "nb.ipynb", ("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    if (
        subprocess.run(["git", "-C", str(tmp_path), "rev-parse"], capture_output=True).returncode
        == 0
    ):
        pytest.skip("the temporary folder is inside a git repository")
    result = check_notebook(tmp_path / "nb.ipynb", against="HEAD")
    assert result.failure is not None and "not in a git repository" in result.failure


@git
def test_an_unknown_revision_names_the_revision(repo):
    result = check_notebook(repo / "nb.ipynb", against="no-such-branch")
    assert result.failure == "no-such-branch is neither a notebook file nor a git revision"


def test_edited_cells_are_those_whose_source_differs():
    old = notebook(("a = 1",), ("print(round(m, 3))", stream("32.922\n")), "Text.")
    new = notebook(("a = 1  \n",), ("print(round(m, 1))", stream("32.9\n")), "Text.")
    assert edited_cells(new, old) == {1}
    assert edited_cells(old, old) == set()


def test_fewer_digits_against_a_file_depend_on_whether_the_code_changed(tmp_path):
    prose = "We use dropout 0.25."
    rewrite(tmp_path / "old.ipynb", ("print(d)", stream("0.25\n")), prose)
    rewrite(tmp_path / "same.ipynb", ("print(d)", stream("0.3\n")), prose)
    rewrite(tmp_path / "edited.ipynb", ("print(round(d, 1))", stream("0.3\n")), prose)
    against = str(tmp_path / "old.ipynb")
    (found,) = check_notebook(tmp_path / "same.ipynb", against=against).findings
    assert (found.kind, found.suggestion) == ("stale", "0.30")
    (found,) = check_notebook(tmp_path / "edited.ipynb", against=against).findings
    assert found.kind == "unchecked"


def test_code_changed_is_any_cell_edited_added_or_removed():
    old = notebook(("a = 1",), ("print(round(m, 3))", stream("32.922\n")), "Text.")
    assert not code_changed(old, old)
    assert not code_changed(notebook(("a = 1  \n",), ("print(round(m, 3))",), "More text."), old)
    assert code_changed(notebook(("a = 2",), ("print(round(m, 3))",), "Text."), old)
    assert code_changed(notebook(("a = 1",), ("print(round(m, 3))",), ("b = 2",)), old)
    assert code_changed(notebook(("print(round(m, 3))",), "Text."), old)


def test_fewer_digits_after_an_edit_in_another_cell_are_not_dropped_zeros(tmp_path):
    prose = "The first weight is 0.1235."
    show = ("print(x)", stream("[0.1235 0.4568]\n"))
    rewrite(tmp_path / "old.ipynb", ("np.set_printoptions(precision=4)",), show, prose)
    rewrite(
        tmp_path / "new.ipynb",
        ("np.set_printoptions(precision=2)",),
        ("print(x)", stream("[0.12 0.46]\n")),
        prose,
    )
    (found,) = check_notebook(tmp_path / "new.ipynb", against=str(tmp_path / "old.ipynb")).findings
    assert found.kind == "unchecked" and "fewer digits" in found.note


def test_moving_a_cell_is_a_change_of_code():
    first = notebook_dict(
        ("import numpy as np",), ("print(x)",), "The value is 0.1235.", ("np.set()",)
    )
    for n, cell in enumerate(first["cells"]):
        cell["id"] = f"c{n}"
    moved = {**first, "cells": [first["cells"][i] for i in (0, 3, 1, 2)]}
    old, new = from_dict(first), from_dict(moved)
    assert edited_cells(new, old) == set()  # every cell kept its source
    assert code_changed(new, old)
    assert not code_changed(old, old)


def test_indentation_is_part_of_the_code_but_blank_lines_and_line_ends_are_not():
    def cells(source):
        return notebook(("a = 1",), (source,), "Text.")

    old = cells("if False:\n    x = 1\n    np.set_printoptions(precision=2)")
    assert code_changed(cells("if False:\n    x = 1\nnp.set_printoptions(precision=2)"), old)
    same = "if False:  \n\n    x = 1\n    np.set_printoptions(precision=2)\n"
    assert not code_changed(cells(same), old)
    assert code_changed(cells("if False:\n    x = 1\n    np.set_printoptions(precision=3)"), old)


def test_fewer_digits_after_a_cell_was_moved_or_dedented_are_not_dropped_zeros(tmp_path):
    prose = "The value is 0.1235."
    before = ("print(np.array([0.123456, 2.5]))", stream("[0.123456 2.5     ]\n"))
    after = ("print(np.array([0.123456, 2.5]))", stream("[0.12 2.5 ]\n"))
    option = ("np.set_printoptions(precision=2)",)
    rewrite(tmp_path / "old.ipynb", ("import numpy as np",), before, prose, option)
    rewrite(tmp_path / "moved.ipynb", ("import numpy as np",), option, after, prose)
    hidden = ("if False:\n    x = 1\n    np.set_printoptions(precision=2)",)
    shown = ("if False:\n    x = 1\nnp.set_printoptions(precision=2)",)
    rewrite(tmp_path / "hidden.ipynb", ("import numpy as np",), hidden, before, prose)
    rewrite(tmp_path / "shown.ipynb", ("import numpy as np",), shown, after, prose)
    for new, old in (("moved", "old"), ("shown", "hidden")):
        (found,) = check_notebook(
            tmp_path / f"{new}.ipynb", against=str(tmp_path / f"{old}.ipynb")
        ).findings
        assert (found.kind, found.suggestion) == ("unchecked", None), new
