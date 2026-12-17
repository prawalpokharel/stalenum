"""Reading .ipynb files with the standard library only."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Cell", "Notebook", "NotebookError", "from_dict", "load"]

IGNORE_TAG = "stalenum-ignore"


class NotebookError(Exception):
    """The file is not a notebook this tool can read."""


@dataclass
class Cell:
    index: int  # 0-based position in the notebook
    kind: str  # "markdown", "code" or "raw"
    source: str
    id: str | None = None
    tags: list[str] = field(default_factory=list)
    outputs: list[dict] = field(default_factory=list)
    execution_count: int | None = None

    @property
    def number(self) -> int:
        """1-based position, the way editors count cells."""
        return self.index + 1

    @property
    def ignored(self) -> bool:
        return IGNORE_TAG in self.tags


@dataclass
class Notebook:
    cells: list[Cell]
    metadata: dict
    raw: dict  # the normalised notebook document
    path: Path | None = None

    @property
    def kernel_name(self) -> str | None:
        return _dict(self.metadata.get("kernelspec")).get("name")

    @property
    def language(self) -> str:
        spec = _dict(self.metadata.get("kernelspec"))
        info = _dict(self.metadata.get("language_info"))
        return str(spec.get("language") or info.get("name") or "").lower()


def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _join(value: object) -> str:
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return value if isinstance(value, str) else ""


def from_dict(doc: dict, path: Path | None = None) -> Notebook:
    """Build a Notebook from a parsed .ipynb document (nbformat 4)."""
    if not isinstance(doc, dict) or "cells" not in doc:
        if isinstance(doc, dict) and "worksheets" in doc:
            raise NotebookError(
                "nbformat 3 notebook; convert it first with "
                "`jupyter nbconvert --to notebook --inplace`"
            )
        raise NotebookError("not a Jupyter notebook (no 'cells' list)")
    major = doc.get("nbformat", 4)
    if str(major) != "4":
        raise NotebookError(f"nbformat {major} is not supported, only nbformat 4")
    if not isinstance(doc["cells"], list) or not all(isinstance(c, dict) for c in doc["cells"]):
        raise NotebookError("not a Jupyter notebook ('cells' is not a list of cells)")
    cells: list[Cell] = []
    for index, raw in enumerate(doc["cells"]):
        raw["source"] = _join(raw.get("source"))
        tags = _dict(raw.get("metadata")).get("tags")
        outputs = raw.get("outputs")
        cells.append(
            Cell(
                index=index,
                kind=str(raw.get("cell_type", "raw")),
                source=raw["source"],
                id=raw.get("id"),
                tags=[str(tag) for tag in tags] if isinstance(tags, list) else [],
                outputs=[o for o in outputs if isinstance(o, dict)]
                if isinstance(outputs, list)
                else [],
                execution_count=raw.get("execution_count"),
            )
        )
    return Notebook(cells=cells, metadata=_dict(doc.get("metadata")), raw=doc, path=path)


def loads(text: str, path: Path | None = None) -> Notebook:
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise NotebookError(f"not valid JSON: {exc}") from exc
    except RecursionError as exc:
        raise NotebookError("not a Jupyter notebook (nested too deeply to read)") from exc
    return from_dict(doc, path)


def load(path: str | Path) -> Notebook:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise NotebookError(str(exc)) from exc
    except UnicodeDecodeError as exc:
        raise NotebookError("not UTF-8 text") from exc
    return loads(text, path)
