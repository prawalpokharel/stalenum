"""Checking one notebook from start to finish."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import baseline as _baseline
from . import execute as _execute
from .core import CellDrift, CellError, Finding, Options, analyze
from .notebook import Notebook, NotebookError, load

__all__ = ["Result", "check_notebook"]

# Kinds that say something is wrong, most serious first.
PROBLEM_KINDS = ("stale", "stale-output", "near")


@dataclass
class Result:
    """Everything found in one notebook."""

    path: str
    mode: str  # "exec", "stored" or "baseline"
    findings: list[Finding] = field(default_factory=list)
    drift: list[CellDrift] = field(default_factory=list)
    errors: list[CellError] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    kernel: str | None = None
    seconds: float | None = None
    baseline: str | None = None
    notes: list[str] = field(default_factory=list)
    failure: str | None = None  # set when the notebook could not be checked at all
    executed: Notebook | None = None

    @property
    def checked(self) -> int:
        """Prose numbers that were specific enough to be compared with the outputs."""
        skip = {"skipped", "code_cells"}
        return sum(count for kind, count in self.counts.items() if kind not in skip)

    def of_kind(self, kind: str) -> list[Finding]:
        return [finding for finding in self.findings if finding.kind == kind]

    def to_dict(self) -> dict:
        prose = {kind: count for kind, count in sorted(self.counts.items()) if kind != "code_cells"}
        doc: dict = {
            "path": self.path,
            "mode": self.mode,
            "prose": {"checked": self.checked, **prose},
            "code_cells": self.counts.get("code_cells", 0),
            "findings": [finding.to_dict() for finding in self.findings],
            "drift": [drift.to_dict() for drift in self.drift],
            "errors": [error.to_dict() for error in self.errors],
        }
        for key in ("kernel", "seconds", "baseline", "failure"):
            value = getattr(self, key)
            if value is not None:
                doc[key] = round(value, 3) if key == "seconds" else value
        if self.notes:
            doc["notes"] = self.notes
        return doc


def _stored_outputs(nb: Notebook) -> dict[int, list[dict]]:
    return {cell.index: cell.outputs for cell in nb.cells if cell.kind == "code"}


def check_notebook(
    path: str | Path,
    *,
    execute: bool = True,
    against: str | None = None,
    options: Options | None = None,
    kernel: str | None = None,
    timeout: float | None = 600,
    cwd: str | Path | None = None,
) -> Result:
    """Check the prose numbers of one notebook.

    By default the notebook is run in a fresh kernel and the prose is compared
    with both the stored and the fresh outputs. With ``execute=False`` only the
    stored outputs are used. With ``against`` (a git revision or a notebook
    file) the outputs of that earlier version are the old ones and the outputs
    stored in ``path`` are the new ones, and nothing is run.
    """
    path = Path(path)
    mode = "baseline" if against else ("exec" if execute else "stored")
    result = Result(path=str(path), mode=mode)
    try:
        nb = load(path)
    except NotebookError as exc:
        result.failure = str(exc)
        return result

    old = _stored_outputs(nb)
    new: dict[int, list[dict]] | None = None
    code_changed = False
    if against:
        try:
            previous, result.baseline = _baseline.load_baseline(path, against)
        except _baseline.BaselineError as exc:
            result.failure = str(exc)
            return result
        new = old
        if previous is None:
            old = {}
            result.notes.append(f"not present at {against}, so there is nothing to compare with")
        else:
            old = _baseline.map_outputs(nb, previous)
            code_changed = _baseline.code_changed(nb, previous)
    elif execute:
        try:
            run = _execute.execute(nb, kernel=kernel, timeout=timeout, cwd=cwd)
        except (_execute.ExecutionUnavailable, _execute.ExecutionFailed) as exc:
            result.failure = str(exc)
            return result
        result.kernel, result.seconds = run.kernel, run.seconds
        result.notes.extend(run.notes)
        result.executed = run.notebook
        new = _stored_outputs(run.notebook)
        # The fresh run goes from top to bottom. The stored outputs came from the same
        # code only if they did too.
        code_changed = not _baseline.ran_fresh(nb)

    result.findings, result.drift, result.errors, result.counts = analyze(
        nb, old, new, options, history=mode == "baseline", code_changed=code_changed
    )
    if mode != "stored" and not result.notes and not any(old.values()):
        result.notes.append(
            "no stored outputs to anchor to, so the prose was only compared with the new outputs"
        )
    return result
