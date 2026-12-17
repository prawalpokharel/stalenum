"""The text of a code cell's outputs, and the numbers in it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from .numbers import Number, blank, mask_common, scan

__all__ = ["OutputView", "view"]

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
# A repr that carries no data, such as "<Figure size 640x480 with 1 Axes>".
_OPAQUE = re.compile(r"^\s*[\[(]?<[^<>\n]*>(?:,\s*<[^<>\n]*>)*,?[\])]?\s*$")

_VOLATILE = [
    # %time and %timeit
    re.compile(r"^[ \t]*(?:CPU times|Wall time|Compiler time)\b[^\n]*$", re.M),
    re.compile(r"^[^\n]*\bper loop \(mean [^\n]*$", re.M),
    re.compile(r"^[^\n]*\b\d+ loops?, best of \d+[^\n]*$", re.M),
    # progress bars
    re.compile(r"^[^\n]*\d+%\|[^\n]*$", re.M),
    re.compile(r"^[^\n]*\[[^\]\n]*(?:it/s|s/it)[^\]\n]*\][^\n]*$", re.M),
    # per-step timings printed by training loops
    re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|us|µs|ns|s)/(?:step|epoch|sample|it|batch)\b"),
    re.compile(r"(?<=- )\d+(?:\.\d+)?s\b(?= )"),
    re.compile(r"\bETA:?\s*\d+[:\d]*s?\b"),
]

_BLOCK_TAGS = {
    "p",
    "div",
    "br",
    "tr",
    "li",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "caption",
    "pre",
    "ul",
    "ol",
    "dl",
    "dt",
    "dd",
    "section",
    "article",
    "header",
    "footer",
    "hr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "blockquote",
}
_CELL_TAGS = {"td", "th"}
_SKIP_TAGS = {"script", "style", "svg", "head", "template", "noscript"}


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self.skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in _CELL_TAGS:
            self.parts.append("  ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self.skip = max(self.skip - 1, 0)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in _CELL_TAGS:
            self.parts.append("  ")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Visible text of an HTML fragment, one table row per line."""
    parser = _HTMLText()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # malformed markup: fall back to stripping tags
        return re.sub(r"<[^<>]*>", " ", html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def _join(value: object) -> str:
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return value if isinstance(value, str) else ""


def _carriage_returns(text: str) -> str:
    """Keep what a terminal would show after carriage returns redraw a line."""
    if "\r" not in text:
        return text
    lines = []
    for line in text.replace("\r\n", "\n").split("\n"):
        pieces = [piece for piece in line.split("\r") if piece]
        lines.append(pieces[-1] if pieces else "")
    return "\n".join(lines)


def _bundle_text(data: object) -> str:
    if not isinstance(data, dict):
        return ""
    plain = _join(data.get("text/plain"))
    if plain.strip() and not _OPAQUE.match(plain):
        return plain
    if "text/markdown" in data:
        return _join(data["text/markdown"])
    if "text/html" in data:
        return html_to_text(_join(data["text/html"]))
    if "text/latex" in data:
        return _join(data["text/latex"])
    return ""


@dataclass
class OutputView:
    """One version of a code cell's outputs, reduced to text and numbers."""

    text: str = ""
    masked: str = ""
    numbers: list[Number] = field(default_factory=list)
    error: tuple[str, str] | None = None  # name and message of the first error
    has_output: bool = False


def mask(text: str) -> str:
    """Blank the parts of output text that change on every run or are not quantities."""
    for pattern in _VOLATILE:
        text = blank(pattern, text)
    return mask_common(text)


def view(outputs: list[dict] | None) -> OutputView:
    """Collect the text and numbers of a list of notebook outputs.

    Standard output and rich results are read. Standard error, images and
    tracebacks are not.
    """
    result = OutputView()
    if not outputs:
        return result
    result.has_output = True
    parts: list[str] = []
    for output in outputs:
        if not isinstance(output, dict):
            continue
        kind = output.get("output_type")
        if kind == "stream":
            if output.get("name", "stdout") == "stdout":
                parts.append(_carriage_returns(_join(output.get("text"))))
        elif kind in ("execute_result", "display_data"):
            parts.append(_bundle_text(output.get("data")))
        elif kind == "error" and result.error is None:
            result.error = (str(output.get("ename", "Error")), str(output.get("evalue", "")))
    text = "\n".join(part.rstrip("\n") for part in parts if part.strip())
    text = _ANSI.sub("", text).replace("\b", "").replace("\x00", " ")
    result.text = text
    result.masked = mask(text)
    result.numbers = scan(text, result.masked)
    return result
