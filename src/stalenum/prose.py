"""Numbers typed in a markdown cell.

The text is masked first, so that digits which are not claims about a result
are never read: code, link targets, HTML attributes, heading and list
numbering, references such as "Figure 3", citations, dates and subscripts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .numbers import Number, blank, mask_common, printable, scan

__all__ = ["ProseNumber", "extract"]

_DIRECTIVE = re.compile(r"<!--\s*stalenum:\s*(ignore-cell|ignore|off|on)\s*-->", re.I)
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")

_YEAR = r"(?:1[89]|20)\d\d"
_LABEL_WORDS = (
    r"fig(?:ure)?s?|tables?|tbl|chapters?|ch|sections?|sec|equations?|eqs?|eqn|steps?"
    r"|exercises?|problems?|questions?|parts?|pages?|lectures?|labs?|weeks?|listings?"
    r"|algorithms?|appendi(?:x|ces)|examples?|cells?|lines?|versions?|homework|hw"
    r"|assignments?|tasks?|items?|notes?|theorems?|lemmas?|propositions?"
    r"|corollar(?:y|ies)|definitions?|volumes?|issues?|python"
)
_REF = r"\d+(?:\.\d+)*"

_MASKS: list[tuple[re.Pattern[str], int | str]] = [
    # inline code, with any number of backticks
    (re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)"), 0),
    (re.compile(r"<!--.*?-->", re.S), 0),
    (re.compile(r"<(script|style)\b.*?</\1\s*>", re.S | re.I), 0),
    # images, then the target of links and reference links
    (re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)"), 0),
    (re.compile(r"\]\(([^)\n]*)\)"), 1),
    (re.compile(r"\](\[[^\]\n]*\])"), 1),
    (re.compile(r"^[ \t]{0,3}\[[^\]\n]+\]:[^\n]*$", re.M), 0),
    # HTML tags and their attributes
    (re.compile(r"</?[A-Za-z][^<>\n]*>"), 0),
    (re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\])]+"), 0),
    (re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), 0),
    # footnote markers and numeric citations such as [3] or [3, 4]
    (re.compile(r"\[\^[^\]\n]+\]"), 0),
    (re.compile(r"\[\d+(?:\s*[,;–-]\s*\d+)*\]"), 0),
    # heading numbering and ordered-list markers
    (re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+((?:\d+\.)*\d+\.?)(?=[ \t])", re.M), 1),
    (re.compile(r"^[ \t]*(\d+[.)])(?=[ \t])", re.M), 1),
    # "In [12]" and "Out[12]"
    (re.compile(r"\b(?:In|Out)\s?\[\d+\]"), 0),
    # references: "Figure 3", "Table 2.1", "steps 1-3", "p. 280"
    (
        re.compile(
            rf"\b(?:(?:{_LABEL_WORDS})\.?|(?:pp?|no|vol)\.)[ \t]*[\[(#]?[ \t]*{_REF}"
            rf"(?:[ \t]*(?:[-–&]|and|to)[ \t]*{_REF})*[\])]?",
            re.I,
        ),
        0,
    ),
    # years in citations and after a preposition, and decades
    (re.compile(rf"\(\s*{_YEAR}[a-z]?\s*\)"), 0),
    (re.compile(rf",\s*({_YEAR}[a-z]?)\s*[\]);]"), 1),
    (re.compile(rf"et\s+al\.?,?\s*\(?({_YEAR})"), 1),
    (
        re.compile(
            rf"\b(?:in|since|until|during|circa|year|early|late|mid)[ \t-]+({_YEAR})\b", re.I
        ),
        1,
    ),
    (re.compile(rf"\b{_YEAR}s\b"), 0),
    (re.compile(r"~~.+?~~"), 0),
    # subscripts and superscripts written with braces, except powers of a number
    (re.compile(r"(?<![\d.\s])[\^_]\{[^{}\n]{0,60}\}"), 0),
    # underscores used for emphasis, which would otherwise look like identifiers
    (re.compile(r"(?<![A-Za-z0-9\\])_+(?=[^\s_])"), 0),
    (re.compile(r"(?<=[^\s_])_+(?![A-Za-z0-9{])"), 0),
]


@dataclass(frozen=True)
class ProseNumber:
    number: Number
    line: int  # 1-based, within the cell
    context: str  # the text around the number
    at: int = 0  # where the number starts in ``context``


def _mask_fences(text: str) -> str:
    out: list[str] = []
    fence: str | None = None  # the run of backticks or tildes that opened the block
    for line in text.split("\n"):
        m = _FENCE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
                out.append(" " * len(line))
            else:
                out.append(line)
        else:
            closes = m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence)
            if closes and not line[m.end() :].strip():
                fence = None
            out.append(" " * len(line))
    return "\n".join(out)


def mask(text: str) -> str:
    """Blank everything in markdown ``text`` that must not be read as a number."""
    masked = _mask_fences(text)
    for pattern, group in _MASKS:
        masked = blank(pattern, masked, group)
    return mask_common(masked)


def _ignored_lines(text: str) -> tuple[set[int], bool]:
    """Lines switched off by ``<!-- stalenum: ... -->`` comments (0-based)."""
    lines = text.split("\n")
    ignored: set[int] = set()
    off = False
    pending = False
    for i, line in enumerate(lines):
        words = [m.group(1).lower() for m in _DIRECTIVE.finditer(line)]
        if "ignore-cell" in words:
            return set(range(len(lines))), True
        rest = _DIRECTIVE.sub("", line).strip()
        if pending and rest:
            ignored.add(i)
            pending = False
        for word in words:
            if word == "off":
                off = True
            elif word == "on":
                off = False
            elif rest:
                ignored.add(i)
            else:
                pending = True
        if off:
            ignored.add(i)
    return ignored, False


def window(text: str, at: int, length: int, width: int) -> tuple[str, int]:
    """Cut ``text`` to ``width`` characters around the span starting at ``at``.

    Returns the cut text and where the span now starts in it.
    """
    if len(text) <= width:
        return text, at
    room = max(width - 6, length)  # leave space for an ellipsis on each side
    lo = max(min(at - (room - length) // 2, len(text) - room), 0)
    hi = min(lo + room, len(text))
    head = "..." if lo else ""
    tail = "..." if hi < len(text) else ""
    return head + text[lo:hi] + tail, at - lo + len(head)


def _context(line: str, start: int, length: int, width: int = 200) -> tuple[str, int]:
    """The line around a number, with whitespace runs collapsed."""
    reach = 4 * width  # more than the result can show, so a long line is not copied per number
    head = line[max(start - reach, 0) : start]
    tail = line[start + length : start + length + reach]
    before = printable(" ".join(head.split()))
    after = printable(" ".join(tail.split()))
    if before and head[-1:].isspace():
        before += " "
    if after and tail[:1].isspace():
        after = " " + after
    text = before + line[start : start + length] + after
    return window(text, len(before), length, width)


def extract(source: str) -> list[ProseNumber]:
    """Return the numbers typed in a markdown cell."""
    ignored, whole_cell = _ignored_lines(source)
    if whole_cell:
        return []
    lines = source.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    found: list[ProseNumber] = []
    row = 0
    for number in scan(source, mask(source)):
        while row + 1 < len(lines) and starts[row + 1] <= number.start:
            row += 1
        if row in ignored:
            continue
        col = number.start - starts[row]
        context, at = _context(lines[row], col, len(number.raw))
        found.append(ProseNumber(number=number, line=row + 1, context=context, at=at))
    return found
