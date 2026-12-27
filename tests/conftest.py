"""Shared helpers: small notebooks built in memory."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from stalenum.notebook import Notebook, from_dict

FIXTURES = Path(__file__).parent / "fixtures"
HAS_KERNEL = all(importlib.util.find_spec(name) for name in ("nbclient", "ipykernel"))


def stream(text: str) -> dict:
    return {"output_type": "stream", "name": "stdout", "text": text}


def result(text: str, **data: str) -> dict:
    return {
        "output_type": "execute_result",
        "execution_count": 1,
        "metadata": {},
        "data": {"text/plain": text, **data},
    }


def error(name: str, message: str = "") -> dict:
    return {"output_type": "error", "ename": name, "evalue": message, "traceback": []}


def notebook_dict(*cells: str | tuple) -> dict:
    """A notebook from markdown strings and ``(source, outputs...)`` code tuples."""
    body = []
    ran = 0  # a code cell with outputs gets the next count, as one run from the top gives
    for n, cell in enumerate(cells):
        if isinstance(cell, str):
            body.append({"cell_type": "markdown", "id": f"c{n}", "metadata": {}, "source": cell})
        else:
            source, *outputs = cell
            ran += bool(outputs)
            body.append(
                {
                    "cell_type": "code",
                    "id": f"c{n}",
                    "metadata": {},
                    "execution_count": ran if outputs else None,
                    "source": source,
                    "outputs": list(outputs),
                }
            )
    return {
        "cells": body,
        "metadata": {"kernelspec": {"name": "python3", "language": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def notebook(*cells: str | tuple) -> Notebook:
    return from_dict(notebook_dict(*cells))


def outputs_of(nb: Notebook) -> dict[int, list[dict]]:
    return {cell.index: cell.outputs for cell in nb.cells if cell.kind == "code"}


def with_outputs(nb: Notebook, *texts: str | None) -> dict[int, list[dict]]:
    """Fresh outputs for the code cells of ``nb``, one printed text per cell."""
    codes = [cell for cell in nb.cells if cell.kind == "code"]
    assert len(codes) == len(texts)
    return {
        cell.index: [] if text is None else [stream(text)]
        for cell, text in zip(codes, texts, strict=True)
    }


needs_kernel = pytest.mark.skipif(not HAS_KERNEL, reason="needs the exec extra")
