"""The anchored rule.

A number typed in the prose is *anchored* when it agrees with a number in the
stored output of a nearby code cell. It is reported as stale only when the
number that took that place in the fresh output no longer agrees with it.
Numbers that agree with no output are never reported as stale.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass, field, replace

from . import align as _align
from .notebook import Cell, Notebook
from .numbers import (
    Agreement,
    Number,
    agree,
    consistent,
    dropped_zeros,
    refines,
    scan,
    still_agrees,
    suggest,
    with_zeros,
)
from .outputs import OutputView, view
from .prose import ProseNumber, extract

__all__ = ["CellDrift", "CellError", "Finding", "Options", "analyze"]

# How far from a markdown cell the source of a number is looked for, and how
# large an output may be, both by the number of digits the number was typed
# with. A specific number can be traced across the whole notebook. A short one
# agrees with unrelated outputs too easily, so it is only compared with small
# outputs close by. The values were set on real notebooks by pairing the prose
# of one with the outputs of another and counting the agreements.
RADIUS = {1: 1, 2: 2, 3: 3}  # code cells on each side; four digits or more: all
CAPACITY = {1: 1, 2: 20, 3: 200}  # numbers in the output; four digits or more: any


@dataclass
class Options:
    window: int | None = None  # code cells searched on each side; None: by digits, 0: all
    min_digits: int = 2  # typed significant digits a prose number needs to be checked
    rtol: float = 1e-6  # relative tolerance of the drift report
    atol: float = 1e-12  # absolute tolerance of the drift report
    near: bool = False  # also report near misses
    near_rel: float = 0.05  # how close a near miss has to be, relative to the prose number
    near_max_numbers: int = 3  # near misses are only looked for in outputs this small

    def radius(self, digits: int) -> int:
        """Code cells searched on each side for a number with ``digits`` digits; 0 means all."""
        return RADIUS.get(digits, 0) if self.window is None else self.window


@dataclass
class Finding:
    """What happened to one number typed in the prose."""

    kind: str
    cell: int  # 1-based number of the markdown cell
    line: int
    prose: str
    context: str
    source_cell: int | None = None  # 1-based number of the code cell it was matched to
    stored: str | None = None
    fresh: str | None = None
    match: str | None = None
    suggestion: str | None = None
    note: str | None = None
    context_at: int = 0  # where the number starts in ``context``

    def to_dict(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass
class CellDrift:
    """Numbers of a code cell's output that differ between the two versions."""

    cell: int
    status: str
    numbers: int
    changed: int
    max_rel_change: float
    unpaired_stored: int
    unpaired_fresh: int
    examples: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CellError:
    cell: int
    name: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Code:
    cell: Cell
    ordinal: int
    old: OutputView | None = None
    new: OutputView | None = None
    pairs: _align.Alignment | None = None
    literals: list[Number] | None = None  # the numbers typed in the source, read when needed

    def typed(self) -> list[Number]:
        if self.literals is None:
            self.literals = scan(self.cell.source)
        return self.literals

    @property
    def new_error(self) -> tuple[str, str] | None:
        """An error raised by the fresh run that the stored output did not have."""
        if self.new is None or self.new.error is None:
            return None
        if "raises-exception" in self.cell.tags:
            return None
        if self.old is not None and self.old.error and self.old.error[0] == self.new.error[0]:
            return None
        return self.new.error


@dataclass
class _Anchor:
    code: _Code
    idx: int
    number: Number
    how: Agreement
    distance: int
    following: bool


def _capacity(digits: int) -> float:
    return CAPACITY.get(digits, float("inf")) if digits > 0 else 0


class _Index:
    """The numbers of one version of the outputs, sorted so that candidates are found fast."""

    def __init__(self, codes: list[_Code], which: str) -> None:
        self.codes = codes
        self.which = which
        plain: list[tuple[float, int, int]] = []
        as_fraction: list[tuple[float, int, int]] = []  # percentages, divided by 100
        for code in codes:
            output = code.old if which == "old" else code.new
            if code.cell.ignored or output is None:
                continue
            for idx, number in enumerate(output.numbers):
                size = abs(number.approx)
                if size != size or size == float("inf"):
                    continue
                plain.append((size, code.ordinal, idx))
                if number.percent:
                    as_fraction.append((size / 100.0, code.ordinal, idx))
        self.tables = []
        for table in (plain, as_fraction):
            table.sort()
            self.tables.append(([row[0] for row in table], table))

    def output(self, code: _Code) -> OutputView:
        output = code.old if self.which == "old" else code.new
        assert output is not None
        return output

    def close_to(self, p: Number) -> set[tuple[int, int]]:
        """Positions of the numbers within one unit of the last digit of ``p``."""
        hits: set[tuple[int, int]] = set()
        for shift in (0, -2) if p.percent else (0,):
            target = abs(p.approx) * 10.0**shift
            slack = 1.01 * 10.0 ** (p.exp + shift)
            for keys, table in self.tables:
                lo = bisect_left(keys, target - slack)
                hi = bisect_right(keys, target + slack)
                hits.update((ordinal, idx) for _, ordinal, idx in table[lo:hi])
        return hits


def _candidates(index: _Index, before: int, p: Number, opts: Options) -> list[_Anchor]:
    """Output numbers near a markdown cell that agree with the prose number, best first."""
    radius = opts.radius(p.digits)
    limit = _capacity(p.digits)
    found: list[_Anchor] = []
    for ordinal, idx in index.close_to(p):
        following = ordinal >= before
        distance = ordinal - before + 1 if following else before - ordinal
        if radius and distance > radius:
            continue
        code = index.codes[ordinal]
        numbers = index.output(code).numbers
        if len(numbers) > limit:
            continue
        how = agree(p, numbers[idx])
        if how is not None:
            found.append(_Anchor(code, idx, numbers[idx], how, distance, following))
    found.sort(key=lambda a: (a.distance, a.following, a.how.rank, a.idx))
    return found


def _input_literal(
    codes: list[_Code], anchor: _Anchor, p: Number, opts: Options
) -> tuple[_Code, Number] | None:
    """A number typed in the code that is exactly the prose number, and the cell it is in.

    The matched cell is read, and the code cells before it as far back as the
    anchor search reaches for a number of this length. The literal has to equal
    the prose number in the unit the output is in: "12%" that matched an output
    of 0.1234 is 0.12 there, so ``months = 12`` does not explain it.
    """
    shift = anchor.how.prose_shift - anchor.how.out_shift
    wanted = {abs(p.value).scaleb(shift)}
    if anchor.number.percent:
        wanted.add(abs(p.value).scaleb(shift - 2))  # printed as a percentage, held as a fraction
    radius = opts.radius(p.digits)
    last = anchor.code.ordinal
    first = max(last - radius, 0) if radius else 0
    for code in reversed(codes[first : last + 1]):
        for literal in code.typed():
            if abs(literal.value) in wanted:
                return code, literal
    return None


def _near(
    codes: list[_Code], before: int, pn: ProseNumber, which: str, opts: Options
) -> dict | None:
    """The closest number printed right next to the prose, when it is close but not equal."""
    p = pn.number
    if p.digits < 3 or p.value == 0:
        return None
    best: tuple[float, _Code, Number, Agreement] | None = None
    for ordinal in (before - 1, before):
        if not 0 <= ordinal < len(codes):
            continue
        code = codes[ordinal]
        output = code.new if which == "new" and code.new is not None else code.old
        if code.cell.ignored or output is None:
            continue
        if not 0 < len(output.numbers) <= opts.near_max_numbers:
            continue
        for number in output.numbers:
            for ps in (0, -2) if p.percent else (0,):
                for os_ in (0, -2) if number.percent else (0,):
                    if ps == os_ == -2 or number.exp + os_ > p.exp + ps:
                        continue
                    pv = abs(p.approx) * 10.0**ps
                    ov = number.approx * 10.0**os_
                    if pv == 0:
                        continue
                    if p.negative and ov >= 0:
                        continue  # a typed minus sign has to be matched
                    flipped = ov < 0 and not p.negative
                    rel = abs(pv - abs(ov)) / pv
                    if 0 < rel <= opts.near_rel and (best is None or rel < best[0]):
                        best = (rel, code, number, Agreement("rounded", ps, os_, flipped))
    if best is None:
        return None
    rel, code, number, how = best
    shown = {"fresh" if which == "new" and code.new is not None else "stored": number.raw}
    return {
        "source_cell": code.cell.number,
        "suggestion": suggest(p, number, how),
        "note": f"differs by {rel:.1%}",
        **shown,
    }


def _judge(
    old: _Index,
    new: _Index | None,
    before: int,
    cell: Cell,
    pn: ProseNumber,
    opts: Options,
    history: bool = False,
    pad: bool = True,
) -> Finding:
    p = pn.number
    codes = old.codes
    two = new is not None

    def finding(kind: str, **more: object) -> Finding:
        return Finding(
            kind,
            cell.number,
            pn.line,
            p.raw,
            pn.context,
            context_at=pn.at,
            **more,  # type: ignore[arg-type]
        )

    anchors = _candidates(old, before, p, opts)
    if anchors and not two:
        best = anchors[0]
        return finding(
            "matched",
            source_cell=best.code.cell.number,
            stored=best.number.raw,
            match=best.how.label,
        )
    if anchors:
        best = anchors[0]
        code = best.code
        seen = {
            "source_cell": code.cell.number,
            "stored": best.number.raw,
            "match": best.how.label,
        }
        error = code.new_error
        if error is not None:
            how = "is now an error" if history else "was raised when re-run"
            return finding("unchecked", note=f"{error[0]} {how}", **seen)
        if code.new is None or code.pairs is None or not code.new.numbers:
            return finding("unchecked", note="the fresh output has no numbers", **seen)
        j = code.pairs.old_to_new.get(best.idx)
        fresh = code.new.numbers[j] if j is not None else None
        padded = None
        gained = dropped_zeros(best.number, fresh) if fresh is not None and pad else 0
        if fresh is not None and gained:
            # The same code prints fewer digits in the same notation. Those are trailing
            # zeros that were dropped, so 0.5 after 0.45 is 0.50, and is judged as that.
            if gained <= 3:  # said in the report; a long float needs no explaining
                padded = with_zeros(fresh, gained)
            fresh = replace(fresh, exp=best.number.exp, digits=fresh.digits + gained)
        if fresh is not None and still_agrees(p, fresh, best.how):
            return finding("verified", fresh=fresh.raw, **seen)
        prose_exp = p.exp + best.how.prose_shift
        stored_exp = best.number.exp + best.how.out_shift
        if fresh is not None and prose_exp >= stored_exp and refines(best.number, fresh):
            # The same value with more digits shown: the output did not change. This holds
            # only for prose that claims no more digits than the stored output showed.
            return finding("verified", fresh=fresh.raw, note="same value, more digits", **seen)
        if fresh is not None and consistent(p, fresh, best.how):
            # Fewer digits are printed now, they are not dropped zeros, and the prose still
            # rounds to them. Whether the value changed cannot be told from this output.
            return finding(
                "unchecked",
                fresh=fresh.raw,
                note="the output now shows fewer digits than the prose",
                **seen,
            )
        shown = fresh.raw if fresh is not None else None
        moved = None
        for k, other in enumerate(code.new.numbers):
            if k == j or not still_agrees(p, other, best.how):
                continue
            i = code.pairs.new_to_old.get(k)
            if i is None or (code.old is not None and agree(p, code.old.numbers[i]) is not None):
                # Another number in the output is the same and did not change. The one
                # the prose was matched to did, and which of them it quotes is not known.
                return finding(
                    "ambiguous",
                    fresh=shown,
                    note=f"the fresh output still prints {other.raw} elsewhere",
                    **seen,
                )
            moved = moved or other  # it replaced a different number
        for other_anchor in anchors[1:]:
            oc = other_anchor.code
            if oc.new is None or oc.pairs is None or oc.new_error is not None:
                continue
            k = oc.pairs.old_to_new.get(other_anchor.idx)
            if k is not None and still_agrees(p, oc.new.numbers[k], other_anchor.how):
                return finding(
                    "ambiguous",
                    fresh=fresh.raw if fresh is not None else None,
                    note=f"cell {oc.cell.number} still prints {oc.new.numbers[k].raw}",
                    **seen,
                )
        if moved is not None:
            return finding(
                "ambiguous",
                fresh=shown,
                note=f"the fresh output prints {moved.raw} in place of another number",
                **seen,
            )
        if new is not None:
            for late in _candidates(new, before, p, opts):
                if late.code is not code and still_agrees(p, late.number, best.how):
                    return finding(
                        "ambiguous",
                        fresh=shown,
                        note=f"cell {late.code.cell.number} now prints {late.number.raw}",
                        **seen,
                    )
        typed = _input_literal(codes, best, p, opts) if best.how.kind != "exact" else None
        if typed is not None:
            # A simulated estimate rounds to the parameter it was simulated from. The prose
            # then states the parameter, which is still what the code says.
            return finding(
                "ambiguous",
                fresh=shown,
                note=f"the code of cell {typed[0].cell.number} has {typed[1].raw}, "
                "so the prose may state an input",
                **seen,
            )
        if fresh is None:
            return finding("stale", note="nothing in the fresh output matches", **seen)
        return finding(
            "stale",
            fresh=fresh.raw,
            suggestion=suggest(p, fresh, best.how),
            note=f"{fresh.raw} is read as {padded}" if padded else None,
            **seen,
        )

    if new is not None:
        fresh_anchors = _candidates(new, before, p, opts)
        if fresh_anchors:
            best = fresh_anchors[0]
            code = best.code
            seen = {
                "source_cell": code.cell.number,
                "fresh": best.number.raw,
                "match": best.how.label,
            }
            i = code.pairs.new_to_old.get(best.idx) if code.pairs is not None else None
            stored = code.old.numbers[i] if i is not None and code.old is not None else None
            if stored is None:
                return finding("verified", note="matches the fresh output only", **seen)
            if agree(p, stored) is not None:
                return finding("verified", stored=stored.raw, **seen)
            if history:
                # The earlier version printed something else, and the prose was brought along.
                return finding(
                    "verified", stored=stored.raw, note="updated together with the output", **seen
                )
            return finding("stale-output", stored=stored.raw, **seen)

    if opts.near:
        near = _near(codes, before, pn, "new" if two else "old", opts)
        if near is not None:
            return finding("near", **near)
    return finding("untraceable")


def analyze(
    nb: Notebook,
    old: dict[int, list[dict]],
    new: dict[int, list[dict]] | None,
    opts: Options | None = None,
    *,
    history: bool = False,
    code_changed: bool = False,
) -> tuple[list[Finding], list[CellDrift], list[CellError], Counter]:
    """Compare the prose of ``nb`` with two versions of its outputs.

    ``old`` and ``new`` map the index of a code cell to its outputs. ``old``
    holds the stored outputs. ``new`` holds the outputs of the fresh run, or is
    None when there is nothing to compare the stored outputs with.

    With ``history`` the old outputs come from an earlier version of the
    notebook and the new ones are those stored in it now. Prose that agrees
    with the new outputs is then up to date, whatever the earlier version said.
    ``code_changed`` says that the code is not the code that produced the old
    outputs. An output with fewer digits is then not read as dropped zeros.
    """
    opts = opts or Options()
    two = new is not None
    codes: list[_Code] = []
    drifts: list[CellDrift] = []
    errors: list[CellError] = []
    for cell in nb.cells:
        if cell.kind != "code":
            continue
        code = _Code(cell=cell, ordinal=len(codes))
        if cell.index in old:
            code.old = view(old[cell.index])
        if new is not None and cell.index in new:
            code.new = view(new[cell.index])
        codes.append(code)
        if code.new_error is not None and not cell.ignored:
            errors.append(CellError(cell.number, *code.new_error))
        if code.old is None or code.new is None:
            continue
        code.pairs = _align.align(code.old, code.new)
        if cell.ignored or not code.old.has_output or code.new_error is not None:
            continue
        d = _align.drift(code.old, code.new, code.pairs, rtol=opts.rtol, atol=opts.atol)
        if d.status in ("numbers changed", "structure changed"):
            drifts.append(
                CellDrift(
                    cell=cell.number,
                    status=d.status,
                    numbers=d.numbers,
                    changed=d.changed,
                    max_rel_change=d.max_rel_change,
                    unpaired_stored=d.unpaired_old,
                    unpaired_fresh=d.unpaired_new,
                    examples=d.examples,
                )
            )

    old_index = _Index(codes, "old")
    new_index = _Index(codes, "new") if two else None
    findings: list[Finding] = []
    counts: Counter = Counter()
    before = 0
    for cell in nb.cells:
        if cell.kind == "code":
            before += 1
            continue
        if cell.kind != "markdown" or cell.ignored:
            continue
        for pn in extract(cell.source):
            if pn.number.digits < opts.min_digits:
                counts["skipped"] += 1
                continue
            found = _judge(old_index, new_index, before, cell, pn, opts, history, not code_changed)
            counts[found.kind] += 1
            findings.append(found)
    counts["code_cells"] = len(codes)
    return findings, drifts, errors, counts
