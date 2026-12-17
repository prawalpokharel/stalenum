"""Turning results into a readable table or a JSON document."""

from __future__ import annotations

from . import __version__
from .check import Result
from .core import Finding, Options
from .numbers import printable
from .prose import window

__all__ = ["render_text", "to_json"]

DEFAULT_KINDS = ("stale", "stale-output", "near")
ALL_KINDS = (
    "stale",
    "stale-output",
    "near",
    "ambiguous",
    "unchecked",
    "verified",
    "matched",
    "untraceable",
)

_LABELS = {
    "stale": "STALE",
    "stale-output": "OLD OUTPUT",
    "near": "NEAR",
    "ambiguous": "ambiguous",
    "unchecked": "unchecked",
    "verified": "ok",
    "matched": "matched",
    "untraceable": "no source",
}
_MEANING = {
    "stale": "the prose matched the stored output, and the new output says something else",
    "stale-output": "the prose matches the new output, and the stored output says something else",
    "near": "close to the only number printed next to it, but not equal",
    "ambiguous": "the matched output changed, and the prose may still be right (see the note)",
    "unchecked": "the matched cell gave nothing to compare the number with this time",
    "verified": "agrees with the stored output and with the new one",
    "matched": "agrees with a stored output",
    "untraceable": "agrees with no nearby output, so nothing can be said about it",
}
# With a baseline, the old outputs are the earlier version's and the new ones are stored.
_MEANING_BASELINE = {
    "stale": "the prose matched the earlier output, and the output stored now says something else",
    "ambiguous": "the matched output changed, and the prose may still be right (see the note)",
    "unchecked": "the matched cell has no comparable output any more",
    "verified": "agrees with the output stored now",
    "untraceable": "agrees with no nearby output, so nothing can be said about it",
}
_COLORS = {"STALE": "31;1", "OLD OUTPUT": "33;1", "NEAR": "33"}
_SUMMARY_ORDER = (
    ("stale", "stale"),
    ("stale-output", "matching only the new output"),
    ("near", "near misses"),
    ("ambiguous", "ambiguous"),
    ("unchecked", "unchecked"),
    ("verified", "verified"),
    ("matched", "matching a stored output"),
    ("untraceable", "not traceable"),
)


def _paint(text: str, code: str | None, color: bool) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if color and code else text


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(width - 3, 0)] + "..."


def _room(rows: list[list[str]], header: list[str], width: int) -> int:
    """Characters left for the last column once the others are laid out."""
    used = 0
    for i, title in enumerate(header[:-1]):
        used += max([len(title), *(len(row[i]) for row in rows)]) + 2
    return max(width - used - 2, 24)


def _table(rows: list[list[str]], header: list[str], *, color: bool) -> list[str]:
    """Left-aligned columns under a header."""
    widths = [max([len(title), *(len(row[i]) for row in rows)]) for i, title in enumerate(header)]
    lines = []
    for n, row in enumerate([header, *rows]):
        cells = [value.ljust(widths[i]) for i, value in enumerate(row)]
        if n and color:
            cells[0] = _paint(cells[0], _COLORS.get(row[0]), color)
        lines.append("  " + "  ".join(cells).rstrip())
    lines.insert(1, "  " + "  ".join("-" * min(w, 40) for w in widths))
    return lines


def _short(raw: str | None, width: int = 14) -> str:
    """A number for a table column: long floats are cut, and marked as cut."""
    if not raw:
        return "-"
    return raw if len(raw) <= width else raw[: width - 2] + ".."


def _finding_row(finding: Finding) -> list[str]:
    return [
        _LABELS.get(finding.kind, finding.kind),
        f"{finding.cell}:{finding.line}",
        finding.prose,
        f"cell {finding.source_cell}" if finding.source_cell else "-",
        _short(finding.stored),
        _short(finding.fresh),
        finding.suggestion or "-",
    ]


def _finding_context(finding: Finding, room: int) -> str:
    note = f"[{finding.note}] " if finding.note else ""
    context, _ = window(
        finding.context, finding.context_at, len(finding.prose), max(room - len(note), 24)
    )
    return note + context


def _percent(value: float) -> str:
    if value >= 0.1:
        return f"{value:.0%}"
    if value >= 0.001:
        return f"{value:.1%}"
    return f"{value:.1e}"


def _status_line(result: Result) -> str:
    cells = result.counts.get("code_cells", 0)
    if result.mode == "exec":
        took = f" in {result.seconds:.1f} s" if result.seconds is not None else ""
        noun = "cell" if cells == 1 else "cells"
        return f"re-ran {cells} code {noun}{took} (kernel {result.kernel})"
    if result.mode == "baseline":
        return f"compared the stored outputs with those at {result.baseline}, nothing was run"
    return "compared the prose with the stored outputs, nothing was run"


def _summary(result: Result) -> str:
    parts = []
    for kind, words in _SUMMARY_ORDER:
        count = result.counts.get(kind, 0)
        if count:
            parts.append(f"{count} {words}")
    checked = result.checked
    noun = "number" if checked == 1 else "numbers"
    text = f"prose: {checked} {noun} checked"
    if parts:
        text += ": " + ", ".join(parts)
    if result.mode != "stored":
        changed, cells = len(result.drift), result.counts.get("code_cells", 0)
        noun = "cell" if cells == 1 else "cells"
        text += f"\n  outputs: {changed} of {cells} code {noun} changed"
        if result.errors:
            text += f", {len(result.errors)} raised an error"
    return text


def render_text(
    results: list[Result],
    *,
    show: tuple[str, ...] = DEFAULT_KINDS,
    color: bool = False,
    width: int = 120,
    legend: bool = True,
) -> str:
    """The report as plain text, one block per notebook."""
    lines: list[str] = []
    seen_kinds: set[str] = set()
    for result in results:
        lines.append(_paint(result.path, "1", color))
        if result.failure:
            lines.append(f"  could not be checked: {result.failure}".replace("\n", "\n  "))
            lines.append("")
            continue
        lines.append("  " + _status_line(result))
        for note in result.notes:
            lines.append(f"  note: {note}")
        lines.append("")

        old, new = ("before", "now") if result.mode == "baseline" else ("stored", "new")
        shown = [finding for finding in result.findings if finding.kind in show]
        shown.sort(key=lambda f: (ALL_KINDS.index(f.kind), f.cell, f.line))
        if shown:
            seen_kinds.update(finding.kind for finding in shown)
            header = [
                "kind",
                "cell:line",
                "prose",
                "from",
                old,
                new,
                "suggested",
                "context",
            ]
            rows = [_finding_row(finding) for finding in shown]
            room = _room(rows, header, width)
            for row, finding in zip(rows, shown, strict=True):
                row.append(_finding_context(finding, room))
            lines.extend(_table(rows, header, color=color))
            lines.append("")

        if result.errors:
            if result.mode == "baseline":
                lines.append("  errors in the stored outputs that the earlier version did not have")
            else:
                lines.append("  errors when re-run")
            for error in result.errors:
                message = _clip(" ".join(printable(error.message).split()), max(width - 30, 40))
                lines.append(f"    cell {error.cell}: {error.name}: {message}")
            lines.append("")

        if result.drift:
            header = ["output", "changed", "largest", f"{old} -> {new}"]
            rows = []
            for drift in result.drift:
                changed = f"{drift.changed} of {drift.numbers}" if drift.changed else "layout"
                largest = _percent(drift.max_rel_change) if drift.changed else "-"
                rows.append([f"cell {drift.cell}", changed, largest])
            room = _room(rows, header, width)
            for row, drift in zip(rows, result.drift, strict=True):
                detail = ", ".join(f"{_short(a)} -> {_short(b)}" for a, b in drift.examples)
                extra = [
                    f"{count} {what}"
                    for count, what in (
                        (drift.unpaired_stored, "removed"),
                        (drift.unpaired_fresh, "added"),
                    )
                    if count
                ]
                if extra:
                    detail += ("; " if detail else "") + "numbers " + ", ".join(extra)
                row.append(_clip(detail or "-", room))
            lines.extend(_table(rows, header, color=False))
            lines.append("")

        lines.append("  " + _summary(result))
        lines.append("")

    if legend and seen_kinds:
        baseline = any(result.mode == "baseline" for result in results)
        meaning = {**_MEANING, **_MEANING_BASELINE} if baseline else _MEANING
        for kind in ALL_KINDS:
            if kind in seen_kinds:
                lines.append(f"{_LABELS[kind]}: {meaning[kind]}")
        lines.append("")

    if len(results) > 1:
        failed = sum(1 for result in results if result.failure)
        stale = sum(result.counts.get("stale", 0) for result in results)
        with_stale = sum(1 for result in results if result.counts.get("stale", 0))
        drifted = sum(1 for result in results if result.drift)
        noun = "number" if stale == 1 else "numbers"
        text = f"{len(results)} notebooks: {stale} stale {noun} in {with_stale}"
        if any(result.mode != "stored" for result in results):
            text += f", changed outputs in {drifted}"
        if failed:
            text += f", {failed} could not be checked"
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def to_json(results: list[Result], options: Options) -> dict:
    """The full report, including the numbers the text report leaves out by default."""
    totals: dict[str, int] = {}
    for result in results:
        for kind, count in result.counts.items():
            if kind != "code_cells":
                totals[kind] = totals.get(kind, 0) + count
    return {
        "stalenum": __version__,
        "options": {
            "window": options.window,
            "min_digits": options.min_digits,
            "rtol": options.rtol,
            "atol": options.atol,
            "near": options.near,
        },
        "summary": {
            "notebooks": len(results),
            "failed": sum(1 for result in results if result.failure),
            "cells_with_drift": sum(len(result.drift) for result in results),
            "cell_errors": sum(len(result.errors) for result in results),
            "prose": dict(sorted(totals.items())),
        },
        "notebooks": [result.to_dict() for result in results],
    }
