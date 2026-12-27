"""An earlier version of a notebook as the baseline, from git or from a file.

With a baseline no kernel is needed: the outputs stored in the earlier version
are the old ones, and the outputs stored in the notebook being checked are the
new ones.
"""

from __future__ import annotations

import os
import subprocess
from difflib import SequenceMatcher
from pathlib import Path

from .notebook import Cell, Notebook, NotebookError, load, loads

__all__ = [
    "BaselineError",
    "code_changed",
    "edited_cells",
    "load_baseline",
    "map_outputs",
    "ran_fresh",
]


class BaselineError(Exception):
    """The baseline could not be read."""


def load_baseline(path: Path, against: str) -> tuple[Notebook | None, str]:
    """Return the baseline notebook for ``path`` and a description of where it came from.

    ``against`` is a notebook file or a git revision. The notebook is None when
    the file does not exist at that revision, which is the case for a new file.
    """
    candidate = Path(against)
    if candidate.is_file():
        try:
            return load(candidate), str(candidate)
        except NotebookError as exc:
            raise BaselineError(f"{candidate}: {exc}") from exc
    folder = path.resolve().parent
    if _git(folder, "rev-parse", "--git-dir").returncode != 0:
        raise BaselineError(f"{folder} is not in a git repository, and {against} is not a file")
    if _git(folder, "rev-parse", "--verify", "--quiet", f"{against}^{{commit}}").returncode != 0:
        if _git(folder, "rev-parse", "--verify", "--quiet", "HEAD^{commit}").returncode != 0:
            return None, against  # a repository without commits: everything in it is new
        raise BaselineError(f"{against} is neither a notebook file nor a git revision")
    spec = f"{against}:./{path.name}"
    if _git(folder, "cat-file", "-e", spec).returncode != 0:
        return None, against  # the notebook was added after that revision
    proc = _git(folder, "show", spec)
    if proc.returncode != 0:
        message = proc.stderr.decode("utf-8", "replace").strip()
        raise BaselineError(message.splitlines()[-1] if message else f"git show {spec} failed")
    try:
        return loads(proc.stdout.decode("utf-8", "replace"), path), against
    except NotebookError as exc:
        raise BaselineError(f"{path.name} at {against}: {exc}") from exc


def _git(folder: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    """Run git in ``folder``. Decisions are taken from exit codes, never from its messages."""
    env = {**os.environ, "LC_ALL": "C", "LANGUAGE": "C"}
    try:
        return subprocess.run(
            ["git", "-C", str(folder), *args], capture_output=True, check=False, env=env
        )
    except FileNotFoundError as exc:
        raise BaselineError("git is not installed, so --against needs a notebook file") from exc


def _counterparts(current: Notebook, old: Notebook) -> dict[int, Cell]:
    """For each code cell of ``current``, by index, the same cell in ``old``.

    Cells are matched by their id when both notebooks carry ids, otherwise by
    lining up their source. A cell with no counterpart is left out.
    """
    cur = [cell for cell in current.cells if cell.kind == "code"]
    prev = [cell for cell in old.cells if cell.kind == "code"]
    mapped: dict[int, Cell] = {}
    cur_ids = [cell.id for cell in cur]
    prev_ids = {cell.id: cell for cell in prev if cell.id}
    if all(cur_ids) and len(set(cur_ids)) == len(cur_ids) and len(prev_ids) == len(prev):
        for cell in cur:
            if cell.id in prev_ids:
                mapped[cell.index] = prev_ids[cell.id]
        return mapped
    # Cells are paired by their words alone, so that a cell that was only
    # re-spaced is still the same cell. Whether its code changed is _normal's job.
    a = [" ".join(cell.source.split()) for cell in prev]
    b = [" ".join(cell.source.split()) for cell in cur]
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                mapped[cur[j1 + k].index] = prev[i1 + k]
    return mapped


def _normal(cell: Cell) -> str:
    """The source of ``cell`` with blank lines and spaces at line ends left out.

    Indentation is kept, because in Python it decides what the code does.
    """
    lines = (line.rstrip() for line in cell.source.splitlines())
    return "\n".join(line for line in lines if line)


def map_outputs(current: Notebook, old: Notebook) -> dict[int, list[dict]]:
    """For each code cell of ``current``, the outputs of the same cell in ``old``."""
    return {index: cell.outputs for index, cell in _counterparts(current, old).items()}


def edited_cells(current: Notebook, old: Notebook) -> set[int]:
    """The indexes of the code cells of ``current`` whose source differs from ``old``."""
    by_index = {cell.index: cell for cell in current.cells}
    return {
        index
        for index, cell in _counterparts(current, old).items()
        if _normal(cell) != _normal(by_index[index])
    }


def ran_fresh(nb: Notebook) -> bool:
    """True when the stored outputs of ``nb`` come from one fresh run, top to bottom.

    That is when the cells that ran have the execution counts 1, 2, 3 and so on,
    in order, as "Restart and Run All", nbclient and papermill leave them. Counts
    that rise with gaps, or start higher, mean that some cells ran more than once
    or in a kernel that had already run code. A cell with neither a count nor
    outputs did not run, and is left out. A cell with outputs and no count had
    its count cleared, as ``nbstripout --keep-output`` does, so the order of the
    run is not known and it is not taken as fresh.
    """
    counts = []
    for cell in nb.cells:
        if cell.kind != "code":
            continue
        if isinstance(cell.execution_count, int):
            counts.append(cell.execution_count)
        elif cell.outputs:
            return False
    return counts == list(range(1, len(counts) + 1))


def code_changed(current: Notebook, old: Notebook) -> bool:
    """True when ``current`` does not have the code cells of ``old``, each with the same source.

    A print option set in one cell changes what every later cell shows, so one
    edit anywhere means the two sets of outputs came from different code. So
    does moving a cell, or any run but one fresh run from top to bottom.
    """
    if not (ran_fresh(current) and ran_fresh(old)):
        return True
    now = sum(cell.kind == "code" for cell in current.cells)
    then = sum(cell.kind == "code" for cell in old.cells)
    same = _counterparts(current, old)
    if not (now == then == len(same)):
        return True
    order = [same[index].index for index in sorted(same)]
    return order != sorted(order) or bool(edited_cells(current, old))
