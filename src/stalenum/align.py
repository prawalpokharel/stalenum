"""Pairing the numbers of a stored output with those of a fresh one.

The numbers are replaced by a placeholder and the remaining text is compared.
When the text is unchanged, the numbers pair up by position. When lines were
added, removed or reworded, the lines are aligned first and the numbers are
paired inside the lines that still correspond.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .outputs import OutputView

__all__ = ["Alignment", "Drift", "align", "drift"]

_SLOT = "\x00"
_RUNS = re.compile(r"([-=_*~.+|#])\1+")
_TOKEN = re.compile(r"\x00|\w+|[^\w\s]")
# Lines are matched with difflib, whose cost grows with the product of the two lengths.
# Unchanged lines at both ends are set aside first. If what is left is beyond this
# product, it is walked once, looking a few lines ahead for the next line in common.
_MAX_PRODUCT = 1_000_000
_LOOKAHEAD = 12
_ANCHOR_LINES = 3  # unchanged lines in a row that are trusted to be the same lines
_MAX_TOKENS = 6000


@dataclass
class Alignment:
    old_to_new: dict[int, int] = field(default_factory=dict)
    new_to_old: dict[int, int] = field(default_factory=dict)
    text_changed: bool = False

    def pair(self, i: int, j: int) -> None:
        self.old_to_new[i] = j
        self.new_to_old[j] = i


def _skeleton(view: OutputView) -> tuple[list[str], list[list[int]], list[str]]:
    """Per non-empty line: the text with numbers replaced, the numbers on it, and its key.

    The key is what lines are matched by. It is the replaced text, except for a
    row made of numbers only, such as a table row that starts with a year or an
    index. Such rows all look alike, so the first number is kept in the key.
    """
    parts: list[str] = []
    last = 0
    for number in view.numbers:
        parts.append(view.masked[last : number.start])
        parts.append(_SLOT)
        last = number.end
    parts.append(view.masked[last:])
    lines: list[str] = []
    members: list[list[int]] = []
    keys: list[str] = []
    index = 0
    for line in "".join(parts).split("\n"):
        count = line.count(_SLOT)
        normal = _RUNS.sub(r"\1", " ".join(line.split()))
        if normal:
            lines.append(normal)
            members.append(list(range(index, index + count)))
            bare = count >= 2 and not any(c.isalpha() for c in normal)
            keys.append(f"{view.numbers[index].raw}\x01{normal}" if bare else normal)
        index += count
    return lines, members, keys


def _pair_tokens(
    a_lines: list[str], a_idx: list[int], b_lines: list[str], b_idx: list[int], out: Alignment
) -> None:
    """Align two blocks of lines word by word and pair the numbers that line up."""
    a_tokens = _TOKEN.findall("\n".join(a_lines))
    b_tokens = _TOKEN.findall("\n".join(b_lines))
    if len(a_tokens) + len(b_tokens) > _MAX_TOKENS:
        if len(a_idx) == len(b_idx):
            for i, j in zip(a_idx, b_idx, strict=True):
                out.pair(i, j)
        return
    a_slots = [k for k, token in enumerate(a_tokens) if token == _SLOT]
    b_slots = [k for k, token in enumerate(b_tokens) if token == _SLOT]
    a_at = {k: a_idx[n] for n, k in enumerate(a_slots)}
    b_at = {k: b_idx[n] for n, k in enumerate(b_slots)}
    matcher = SequenceMatcher(None, a_tokens, b_tokens, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                if i1 + k in a_at:
                    out.pair(a_at[i1 + k], b_at[j1 + k])
        elif tag == "replace":
            left = [a_at[k] for k in range(i1, i2) if k in a_at]
            right = [b_at[k] for k in range(j1, j2) if k in b_at]
            if len(left) == len(right):
                for i, j in zip(left, right, strict=True):
                    out.pair(i, j)


def _shifted(
    a: list[tuple[str, tuple[str, ...]]],
    i: int,
    b: list[tuple[str, tuple[str, ...]]],
    j: int,
    once: set[tuple[str, tuple[str, ...]]],
) -> tuple[int, int]:
    """Lines to skip on one side so that the lines after the skip are the same on both.

    Three lines in a row have to agree, numbers included, so that one repeated
    value is not taken for a shift. One line is enough when each output prints
    it only once (``once``), as in ``align``. (0, 0) when no shift is close by.
    """
    for skip in range(1, _LOOKAHEAD + 1):
        for x, y in ((i + skip, j), (i, j + skip)):
            if x >= len(a) or y >= len(b) or a[x] != b[y]:
                continue
            if a[x] in once or (
                x + 3 <= len(a) and y + 3 <= len(b) and a[x : x + 3] == b[y : y + 3]
            ):
                return x - i, y - j
    return 0, 0


def _next_in_common(
    a: list[tuple[str, tuple[str, ...]]], i: int, b: list[tuple[str, tuple[str, ...]]], j: int
) -> tuple[int, int]:
    """How many lines to skip on each side to reach the nearest line the two share.

    A line is its key and the numbers on it. The nearest pair with the same key
    and the same numbers is taken, and failing that the nearest pair with the
    same key. Only ``_LOOKAHEAD`` lines are looked at. If nothing is shared, one
    line is skipped on each side, which treats the two as one reworded line.
    """
    by_key = None
    for total in range(1, 2 * _LOOKAHEAD + 1):
        for skip_a in range(max(0, total - _LOOKAHEAD), min(total, _LOOKAHEAD) + 1):
            x, y = i + skip_a, j + total - skip_a
            if x < len(a) and y < len(b) and a[x][0] == b[y][0]:
                if a[x][1] == b[y][1]:
                    return skip_a, total - skip_a
                by_key = by_key or (skip_a, total - skip_a)
    return by_key or (1, 1)


def align(old: OutputView, new: OutputView) -> Alignment:
    """Pair each number in ``old`` with the number that replaced it in ``new``.

    Lines that did not change at all, numbers included, are found first and
    hold the rest in place: runs of three or more, and shorter runs of lines
    that each output prints only once. Between them, lines are matched by
    their wording. So a row added among rows that are worded alike shifts
    nothing, as long as some row near it kept its values.
    """
    out = Alignment()
    a_lines, a_members, a_keys = _skeleton(old)
    b_lines, b_members, b_keys = _skeleton(new)
    if a_keys == b_keys:
        for i in range(len(old.numbers)):
            out.pair(i, i)
        return out
    out.text_changed = a_lines != b_lines
    a_rows = [
        (key, tuple(old.numbers[n].raw for n in row))
        for key, row in zip(a_keys, a_members, strict=True)
    ]
    b_rows = [
        (key, tuple(new.numbers[n].raw for n in row))
        for key, row in zip(b_keys, b_members, strict=True)
    ]

    def same(i: int, j: int) -> None:
        for x, y in zip(a_members[i], b_members[j], strict=True):
            out.pair(x, y)

    def reworded(i: int, j: int) -> None:
        _pair_tokens([a_lines[i]], a_members[i], [b_lines[j]], b_members[j], out)

    def by_wording(i1: int, i2: int, j1: int, j2: int) -> None:
        """Match two stretches of lines that have no unchanged line in common."""
        if i1 == i2 or j1 == j2:
            return
        matcher = SequenceMatcher(None, a_keys[i1:i2], b_keys[j1:j2], autojunk=False)
        for tag, x1, x2, y1, y2 in matcher.get_opcodes():
            x1, x2, y1, y2 = x1 + i1, x2 + i1, y1 + j1, y2 + j1
            if tag == "equal":
                for k in range(x2 - x1):
                    same(x1 + k, y1 + k)
            elif tag == "replace":
                if x2 - x1 == y2 - y1:
                    for k in range(x2 - x1):
                        reworded(x1 + k, y1 + k)
                else:
                    _pair_tokens(
                        a_lines[x1:x2],
                        [n for row in a_members[x1:x2] for n in row],
                        b_lines[y1:y2],
                        [n for row in b_members[y1:y2] for n in row],
                        out,
                    )

    shorter = min(len(a_rows), len(b_rows))
    head = 0
    while head < shorter and a_rows[head] == b_rows[head]:
        same(head, head)
        head += 1
    tail = 0
    while tail < shorter - head and a_rows[-1 - tail] == b_rows[-1 - tail]:
        same(len(a_rows) - 1 - tail, len(b_rows) - 1 - tail)
        tail += 1
    a_end, b_end = len(a_rows) - tail, len(b_rows) - tail

    a_mid, b_mid = a_rows[head:a_end], b_rows[head:b_end]
    a_count, b_count = Counter(a_mid), Counter(b_mid)
    once = {row for row, n in a_count.items() if n == 1 and b_count[row] == 1}

    if (a_end - head) * (b_end - head) > _MAX_PRODUCT:
        a_part, b_part = a_rows[:a_end], b_rows[:b_end]
        i, j = head, head
        while i < a_end and j < b_end:
            if a_keys[i] == b_keys[j]:
                if a_rows[i][1] != b_rows[j][1]:
                    # Lines that are worded alike hide a line that was added or removed.
                    skip_a, skip_b = _shifted(a_part, i, b_part, j, once)
                    i, j = i + skip_a, j + skip_b
                same(i, j)
                i, j = i + 1, j + 1
                continue
            skip_a, skip_b = _next_in_common(a_part, i, b_part, j)
            if skip_a == skip_b:  # as many lines replaced as removed
                for k in range(skip_a):
                    reworded(i + k, j + k)
            i, j = i + skip_a, j + skip_b
        return out

    i, j = head, head
    matcher = SequenceMatcher(None, a_mid, b_mid, autojunk=False)
    for block in matcher.get_matching_blocks():  # the last one is empty and ends both
        x, y = block.a + head, block.b + head
        if 0 < block.size < _ANCHOR_LINES and any(
            row not in once for row in a_rows[x : x + block.size]
        ):
            # One or two lines that look unchanged can be a coincidence, unless each of
            # them is printed only once in both outputs.
            continue
        by_wording(i, x, j, y)
        for k in range(block.size):
            same(x + k, y + k)
        i, j = x + block.size, y + block.size
    return out


@dataclass
class Drift:
    """How the numbers of one code cell changed between two versions of its output."""

    numbers: int = 0  # numbers in the stored output
    paired: int = 0
    changed: int = 0
    max_rel_change: float = 0.0
    unpaired_old: int = 0
    unpaired_new: int = 0
    text_changed: bool = False
    examples: list[tuple[str, str]] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.changed:
            return "numbers changed"
        if self.unpaired_old or self.unpaired_new:
            return "structure changed"
        if self.text_changed:
            return "text changed"
        return "same"


def _rel_change(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    return abs(a - b) / scale if scale else 0.0


def drift(
    old: OutputView,
    new: OutputView,
    pairs: Alignment,
    *,
    rtol: float,
    atol: float,
    max_examples: int = 3,
) -> Drift:
    """Measure the change between paired numbers, ignoring differences within tolerance."""
    out = Drift(numbers=len(old.numbers), text_changed=pairs.text_changed)
    out.paired = len(pairs.old_to_new)
    out.unpaired_old = len(old.numbers) - out.paired
    out.unpaired_new = len(new.numbers) - out.paired
    for i, j in sorted(pairs.old_to_new.items()):
        a, b = old.numbers[i], new.numbers[j]
        if a.value == b.value:
            continue
        x, y = float(a.value), float(b.value)
        if abs(x - y) <= atol + rtol * max(abs(x), abs(y)):
            continue
        out.changed += 1
        out.max_rel_change = max(out.max_rel_change, _rel_change(x, y))
        if len(out.examples) < max_examples:
            out.examples.append((a.raw, b.raw))
    return out
