"""Numbers in text: finding them, and deciding whether two of them agree.

Every number keeps the precision it was typed with. ``0.87`` is "0.87 give or
take half a hundredth", and that precision decides which output values it can
have been copied from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Context, Decimal, InvalidOperation

__all__ = ["Agreement", "Number", "agree", "format_like", "mask_common", "scan", "suggest"]

_CTX = Context(prec=80)

_NEGATIVE_SIGNS = "-−–"  # hyphen-minus, minus sign, en dash
_SIGNS = _NEGATIVE_SIGNS + "+"
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")

_NUM = re.compile(
    r"""
    (?:
        (?P<int>\d{1,3}(?:,\d{3})+(?!\d|,\d)|\d+)(?:\.(?P<frac>\d+))?
      | \.(?P<frac2>\d+)
    )
    (?:[eE](?P<exp>[-+−]?\d+)(?!\w|\.\d))?
    """,
    re.X,
)
# "3.2 x 10^-5", "3.2 \times 10^{-5}", "3.2 × 10⁻⁵"
_TIMES_TEN = re.compile(
    r"\s*(?:\\times|\\cdot|[×·*x])\s*10\s*"
    r"(?:\^\s*\{?\s*(?P<a>[-+−]?\d+)\s*\}?|(?P<b>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))"
)
_POWER = re.compile(r"\s*\^\s*\{?\s*(?P<a>[-+−]?\d+)\s*\}?|(?P<b>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
_PERCENT = re.compile(r"\s?\\?%|\s*(?:percent(?:age\s+points?)?|per\s+cent|pct)\b", re.I)
# Letters straight after digits that make the token a label, not a quantity.
_LABEL_SUFFIXES = {"st", "nd", "rd", "th", "d"}


@dataclass(frozen=True)
class Number:
    """One number as it was typed."""

    raw: str
    value: Decimal
    exp: int  # the last typed digit is worth 10**exp
    digits: int  # significant digits as typed, leading zeros dropped
    percent: bool = False
    negative: bool = False  # typed with an explicit minus sign
    grouped: bool = False  # typed with thousands separators
    sci: bool = False  # typed in scientific notation
    start: int = 0
    end: int = 0
    approx: float = 0.0  # the value as a float, for quick comparisons


@dataclass(frozen=True)
class Agreement:
    """How an output number supports a prose number."""

    kind: str  # "exact", "rounded" or "truncated"
    prose_shift: int = 0  # power of ten applied to the prose value (0, or -2 for a percentage)
    out_shift: int = 0  # power of ten applied to the output value
    magnitude_only: bool = False  # the output is negative and the prose has no sign

    @property
    def rank(self) -> int:
        order = {"exact": 0, "rounded": 1, "truncated": 2}[self.kind]
        return order + (3 if self.magnitude_only else 0)

    @property
    def label(self) -> str:
        return self.kind + (", sign dropped" if self.magnitude_only else "")


def _to_int(text: str) -> int:
    text = text.translate(_SUPERSCRIPTS).replace("−", "-")
    if len(text) > 6:
        return 10**6 if not text.startswith("-") else -(10**6)  # dropped by the exponent limit
    return int(text)


_ESCAPE_SEQUENCE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b\n]*(?:\x07|\x1b\\)?")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """``text`` with control characters written out, so that a terminal does not obey them."""
    return _CONTROL.sub(lambda m: f"\\x{ord(m.group()):02x}", text)


def _spaces(text: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in text)


def blank(pattern: re.Pattern[str], text: str, group: int | str = 0) -> str:
    """Replace every match of ``pattern`` (or one group of it) with spaces, keeping offsets."""

    def repl(m: re.Match[str]) -> str:
        s, e = m.span(group)
        if s < 0:
            return m.group()
        whole, base = m.group(), m.start()
        return whole[: s - base] + _spaces(whole[s - base : e - base]) + whole[e - base :]

    return pattern.sub(repl, text)


# "May" has to be capitalised, so that "30 may be late" keeps its number.
_MONTH = (
    r"(?:[Jj]an(?:uary)?|[Ff]eb(?:ruary)?|[Mm]ar(?:ch)?|[Aa]pr(?:il)?|May|[Jj]une?|[Jj]uly?"
    r"|[Aa]ug(?:ust)?|[Ss]ep(?:t(?:ember)?)?|[Oo]ct(?:ober)?|[Nn]ov(?:ember)?|[Dd]ec(?:ember)?)"
)
# Beyond this power of ten a token is an identifier or a typo, and floats cannot hold it.
_MAX_EXPONENT = 300
_COMMON_MASKS = [
    # terminal escape sequences, whose parameters are not quantities
    _ESCAPE_SEQUENCE,
    # hexadecimal literals and memory addresses
    re.compile(r"\b0[xX][0-9a-fA-F]+\b"),
    # UUIDs
    re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b"),
    # ISO dates and timestamps
    re.compile(
        r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    ),
    # dates written with slashes
    re.compile(r"\b\d{1,4}/\d{1,2}/\d{1,4}\b"),
    # clock times
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:\s?[AaPp]\.?[Mm]\b\.?)?(?![\d:])"),
    # dates written with a month name
    re.compile(
        rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s+\d{{4}})?\b"
        rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\.?(?:\s*,?\s+\d{{4}})?\b"
        rf"|\b{_MONTH}\.?\s*,?\s+\d{{4}}\b"
    ),
    # version strings, section numbers and IP addresses: three or more dotted groups
    re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?!\w|\.\d)"),
    # hash-like tokens: seven or more hex characters with at least two letters and one digit
    re.compile(r"\b(?=(?:\d*[a-f]){2})(?=[a-f]*\d)[0-9a-f]{7,}\b"),
]


def mask_common(text: str) -> str:
    """Blank out digits that are not quantities: dates, times, versions, addresses, hashes."""
    for pattern in _COMMON_MASKS:
        text = blank(pattern, text)
    return text


def scan(text: str, masked: str | None = None) -> list[Number]:
    """Return the numbers in ``text``.

    ``masked`` is a copy of ``text`` of the same length in which everything
    that must not be read (code spans, links, dates) has been blanked.
    """
    t = text if masked is None else masked
    found: list[Number] = []
    pos, n = 0, len(t)
    while pos < n:
        m = _NUM.search(t, pos)
        if m is None:
            break
        s, e = m.span()
        pos = e

        # What comes before: identifiers, labels, exponents and subscripts are not quantities.
        prev = t[s - 1] if s else ""
        if prev and (prev.isalnum() or prev in "_#"):
            continue
        if prev == "." and s >= 2 and (t[s - 2].isalnum() or t[s - 2] == "_"):
            continue
        lead = s - 1 if prev and prev in _SIGNS else s
        before = t[lead - 1] if lead else ""
        if before and before in "^_":
            continue
        if before == "{" and lead >= 2 and t[lead - 2] in "^_":
            continue
        if prev and prev in "-–" and before.isalpha():
            continue  # "COVID-19", "top-5", "utf-8"

        # What comes after.
        nxt = t[e] if e < n else ""
        if nxt == "." and e + 1 < n and t[e + 1].isdigit():
            continue
        times = _TIMES_TEN.match(t, e)
        if times is None and (nxt.isalpha() or nxt == "_"):
            j = e
            while j < n and t[j].isalpha():
                j += 1
            after = t[j] if j < n else ""
            if nxt == "_" or after.isdigit() or after == "_":
                continue
            if t[e:j].lower() in _LABEL_SUFFIXES:
                continue

        int_part = (m["int"] or "").replace(",", "")
        frac_part = m["frac"] or m["frac2"] or ""
        sci_exp = _to_int(m["exp"]) if m["exp"] else 0
        is_sci = m["exp"] is not None
        end = e
        power_of_ten = False

        power = _POWER.match(t, e)
        if power and power.end() > e:
            pos = power.end()
            if int_part != "10" or frac_part or is_sci:
                continue  # the base of some other power, such as 2^10
            sci_exp = _to_int(power["a"] or power["b"])
            end, is_sci, power_of_ten = power.end(), True, True
        elif times:
            sci_exp += _to_int(times["a"] or times["b"])
            end, is_sci = times.end(), True
            pos = end

        if abs(sci_exp) > _MAX_EXPONENT:
            continue

        negative = False
        if (
            prev
            and prev in _SIGNS
            and not (before.isalnum() or (before and before in ")]}%_." + _SIGNS))
        ):
            negative = prev != "+"
            s -= 1

        percent = False
        raw_end = end
        pct = _PERCENT.match(t, end)
        if pct:
            percent = True
            if "%" in pct.group():
                raw_end = pct.end()

        if power_of_ten:
            value, exp, digits = Decimal(1).scaleb(sci_exp), sci_exp, 1
        else:
            typed = f"{int_part or '0'}.{frac_part}" if frac_part else int_part
            value = Decimal(typed)
            if sci_exp:
                value = value.scaleb(sci_exp, _CTX)
            exp = sci_exp - len(frac_part)
            digits = len((int_part + frac_part).lstrip("0"))
        if negative:
            value = -value
        found.append(
            Number(
                raw=text[s:raw_end],
                value=value,
                exp=exp,
                digits=digits,
                percent=percent,
                negative=negative,
                grouped="," in (m["int"] or ""),
                sci=is_sci,
                start=s,
                end=raw_end,
                approx=_to_float(value),
            )
        )
    return found


def _to_float(value: Decimal) -> float:
    try:
        return float(value)
    except (OverflowError, ValueError):
        return float("inf") if value > 0 else float("-inf")


def _agree_values(pv: Decimal, pe: int, ov: Decimal, oe: int) -> str | None:
    if pv == ov:
        return "exact"
    if oe >= pe:
        # The output is no more precise than the prose, so it cannot be its source.
        return None
    unit = Decimal(1).scaleb(pe)
    out_unit = Decimal(1).scaleb(oe)
    # The output is itself rounded, so the value behind it lies within half of
    # its last digit. The prose agrees when that value can round to it.
    if _CTX.multiply(abs(_CTX.subtract(ov, pv)), 2) <= _CTX.add(unit, out_unit):
        return "rounded"
    try:
        if ov.quantize(unit, rounding=ROUND_DOWN, context=_CTX) == pv:
            return "truncated"
    except InvalidOperation:
        pass
    return None


def refines(stored: Number, fresh: Number) -> bool:
    """True when ``fresh`` is the same value as ``stored``, printed with more digits."""
    if fresh.exp >= stored.exp:
        return False
    return _agree_values(stored.value, stored.exp, fresh.value, fresh.exp) in ("exact", "rounded")


def dropped_zeros(stored: Number, fresh: Number) -> int:
    """How many trailing zeros ``fresh`` can be given back, going by ``stored``.

    repr() and round() print as many decimals as a value needs, so the same
    code printing ``0.5`` after ``0.45`` means 0.50. That holds only while the
    two are printed alike: both plain decimals or both in scientific notation,
    with the leading digit in the same place. A column that a library switched
    to scientific notation was rounded, and ``%g`` keeps significant digits,
    not decimals, so a number that crossed a power of ten gets nothing back.
    """
    gained = fresh.exp - stored.exp
    if gained <= 0 or stored.sci != fresh.sci or stored.percent != fresh.percent:
        return 0
    if not stored.value or not fresh.value:
        return 0
    if stored.value.adjusted() != fresh.value.adjusted():
        return 0
    return gained


def with_zeros(number: Number, count: int) -> str:
    """``number`` as it was printed, with ``count`` trailing zeros put back."""
    mantissa, rest = re.match(r"([-+−]?[\d,]*\.?\d*)(.*)", number.raw, re.DOTALL).groups()
    return f"{mantissa}{'' if '.' in mantissa else '.'}{'0' * count}{rest}"


def consistent(prose: Number, out: Number, how: Agreement) -> bool:
    """True when ``out`` shows fewer digits than ``prose`` and ``prose`` rounds to them.

    Such an output can neither confirm the prose number nor contradict it.
    """
    pv, pe = prose.value.scaleb(how.prose_shift), prose.exp + how.prose_shift
    ov, oe = out.value.scaleb(how.out_shift), out.exp + how.out_shift
    if how.magnitude_only and ov < 0:
        ov = -ov
    return oe > pe and _agree_values(ov, oe, pv, pe) in ("exact", "rounded")


def agree(prose: Number, out: Number) -> Agreement | None:
    """Return how ``out`` supports ``prose``, or None when the two disagree.

    A prose number agrees with an output number when the output, taken at the
    precision the prose was typed with, gives the prose number. Percentages are
    also compared as fractions, so ``14.5%`` agrees with ``0.14516``.
    """
    best: Agreement | None = None
    for ps in (0, -2) if prose.percent else (0,):
        for os_ in (0, -2) if out.percent else (0,):
            if ps == os_ == -2:
                continue
            pe = prose.exp + ps
            # Cheap test first: the two values must be within one unit of the prose's last digit.
            gap = abs(abs(prose.approx) * 10.0**ps - abs(out.approx) * 10.0**os_)
            if not gap <= 1.01 * 10.0**pe:
                continue
            pv = prose.value.scaleb(ps)
            ov, oe = out.value.scaleb(os_), out.exp + os_
            kind = _agree_values(pv, pe, ov, oe)
            magnitude_only = False
            if kind is None and not prose.negative and ov < 0:
                kind = _agree_values(pv, pe, -ov, oe)
                magnitude_only = True
            if kind is None or (kind == "truncated" and prose.digits < 3):
                continue  # cutting digits off explains too much for a two-digit number
            found = Agreement(kind, ps, os_, magnitude_only)
            if best is None or found.rank < best.rank:
                best = found
    return best


def still_agrees(prose: Number, out: Number, anchor: Agreement) -> bool:
    """True when ``out`` supports ``prose`` at least as well as the anchor did.

    A prose number that was a rounding of the stored output has to be a
    rounding of the fresh one. Truncation counts only when the anchor was
    itself a truncation, and a negative output only when the anchor was negative.
    """
    found = agree(prose, out)
    if found is None:
        return False
    if found.magnitude_only and not anchor.magnitude_only:
        return False  # the sign flipped
    return found.kind != "truncated" or anchor.kind == "truncated"


def in_prose_units(out: Number, how: Agreement) -> Decimal:
    """The output value expressed on the scale the prose number was typed in."""
    value = out.value.scaleb(how.out_shift - how.prose_shift)
    return -value if how.magnitude_only and value < 0 else value


def format_like(prose: Number, value: Decimal, exp: int | None = None) -> str:
    """Write ``value`` the way ``prose`` was typed: same decimals, separators and percent sign.

    ``exp`` is the place of the last digit that ``value`` is known to. When it is
    coarser than the prose, the result stops there and does not invent digits.
    """
    try:
        if prose.sci:
            text = f"{value:.{max(prose.digits, 1) - 1}e}"
        else:
            last = prose.exp if exp is None else max(prose.exp, exp)
            decimals = max(-last, 0)
            rounded = value.quantize(
                Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN, context=_CTX
            )
            text = f"{rounded:,.{decimals}f}" if prose.grouped else f"{rounded:.{decimals}f}"
    except (InvalidOperation, ValueError):
        return str(value)
    return text + "%" if prose.raw.rstrip().endswith("%") else text


def suggest(prose: Number, out: Number, how: Agreement) -> str:
    """``out`` written the way ``prose`` was typed."""
    exp = out.exp + how.out_shift - how.prose_shift
    return format_like(prose, in_prose_units(out, how), exp)
