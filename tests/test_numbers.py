from __future__ import annotations

from decimal import Decimal

import pytest

from stalenum.numbers import (
    agree,
    format_like,
    mask_common,
    printable,
    refines,
    scan,
    still_agrees,
    suggest,
)


def one(text: str):
    found = scan(text)
    assert len(found) == 1, [n.raw for n in found]
    return found[0]


def raws(text: str) -> list[str]:
    return [n.raw for n in scan(text)]


@pytest.mark.parametrize(
    ("text", "value", "exp", "digits"),
    [
        ("14.63", "14.63", -2, 4),
        ("1,174", "1174", 0, 4),
        ("1,234,567.5", "1234567.5", -1, 8),
        (".5", "0.5", -1, 1),
        ("0.050", "0.050", -3, 2),
        ("3.2e-5", "0.000032", -6, 2),
        ("1.50E+03", "1500", 1, 3),
        ("3.2 x 10^-5", "0.000032", -6, 2),
        (r"3.2 \times 10^{-5}", "0.000032", -6, 2),
        ("3.2×10⁻⁵", "0.000032", -6, 2),
        ("-37.691", "-37.691", -3, 5),
        ("−0.25", "-0.25", -2, 2),
        ("1200", "1200", 0, 4),
    ],
)
def test_scan_reads_value_and_precision(text, value, exp, digits):
    n = one(text)
    assert n.value == Decimal(value)
    assert n.exp == exp
    assert n.digits == digits


@pytest.mark.parametrize("text", ["14.5%", r"14.5\%", "14.5 percent", "14.5 per cent", "14.5 pct"])
def test_scan_marks_percentages(text):
    n = one(text)
    assert n.percent
    assert n.value == Decimal("14.5")


def test_scan_positions_cover_the_typed_text():
    text = "about 1,174 rows and 14.5% missing"
    for n in scan(text):
        assert text[n.start : n.end] == n.raw
    assert raws(text) == ["1,174", "14.5%"]


@pytest.mark.parametrize(
    "text",
    [
        "x1 and y2",
        "COVID-19",
        "the 3rd and 21st rows",
        "version 1.2.3",
        "pandas 2.1.4 was used",
        "a 3D plot",
        "x_1 and y^2",
        "#12",
    ],
)
def test_scan_skips_what_is_not_a_quantity(text):
    assert raws(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "on 2024-03-04",
        "on 3/4/2024",
        "March 4, 2024",
        "at 10:45",
        "took 00:01:32",
        "0x1f",
        "commit 3f2a9c1d",
        "id 123e4567-e89b-12d3-a456-426614174000",
    ],
)
def test_common_masks_hide_dates_times_and_identifiers(text):
    assert [n.raw for n in scan(text, mask_common(text))] == []


def test_masking_keeps_positions():
    text = "on 2024-03-04 we counted 1,174 rows"
    masked = mask_common(text)
    assert len(masked) == len(text)
    (n,) = scan(text, masked)
    assert text[n.start : n.end] == "1,174"


def test_scan_reads_a_number_at_the_very_start():
    assert raws("42 rows") == ["42"]


def test_scan_sentence_punctuation():
    assert raws("It was 3.5. Then 4, then (5.25).") == ["3.5", "4", "5.25"]


def test_scan_range_is_two_positive_numbers():
    low, high = scan("between 10-20 items")
    assert (low.value, high.value) == (Decimal(10), Decimal(20))
    assert not high.negative


def test_scan_comma_list_is_not_a_thousands_group():
    assert raws("values 1,2,3") == ["1", "2", "3"]
    assert raws("10,20") == ["10", "20"]


def kind(prose: str, out: str) -> str | None:
    how = agree(one(prose), one(out))
    return how.kind if how else None


@pytest.mark.parametrize(
    ("prose", "out", "expected"),
    [
        ("14.63", "14.63", "exact"),
        ("0.50", "0.5", "exact"),
        ("1,174", "1174", "exact"),
        ("14.63", "14.6349", "rounded"),
        ("14.64", "14.635", "rounded"),
        ("14.63", "14.635", "rounded"),
        ("0.13", "0.125", "rounded"),
        ("0.12", "0.125", "rounded"),
        ("3.2e-5", "3.2468e-05", "rounded"),
        ("14.5%", "0.14516129", "rounded"),
        ("14.5%", "14.516", "rounded"),
        ("37.69", "-37.691", "rounded"),
        ("27.48", "27.489", "truncated"),
        ("14.63", "14.66", None),
        ("14.63", "14.6", None),
        ("15", "15.852", None),
        ("0.5", "5", None),
        ("-3.5", "3.5", None),
        ("120", "1200", None),
    ],
)
def test_agree(prose, out, expected):
    assert kind(prose, out) == expected


def test_agree_records_unit_and_sign():
    how = agree(one("14.5%"), one("0.14516"))
    assert how is not None and how.prose_shift == -2
    how = agree(one("37.69"), one("-37.691"))
    assert how is not None and how.magnitude_only


def test_truncation_needs_three_typed_digits():
    assert kind("158", "158.52") == "truncated"
    assert kind("15", "15.852") is None


def test_still_agrees_only_truncates_when_the_anchor_did():
    prose = one("27.48")
    cut = agree(prose, one("27.489"))
    assert cut is not None and cut.kind == "truncated"
    assert still_agrees(prose, one("27.481"), cut)
    assert not still_agrees(prose, one("27.471"), cut)

    prose = one("0.45")
    rounded = agree(prose, one("0.4549"))
    assert rounded is not None and rounded.kind == "rounded"
    assert not still_agrees(prose, one("0.4551"), rounded)
    assert still_agrees(prose, one("0.4512"), rounded)


def test_refines_is_the_same_value_with_more_digits():
    assert refines(one("14.635"), one("14.6352"))
    assert refines(one("0.5"), one("0.50"))
    assert not refines(one("14.635"), one("14.6359"))
    assert not refines(one("14.6352"), one("14.635"))


@pytest.mark.parametrize(
    ("prose", "out", "expected"),
    [
        ("32.9", "32.477", "32.5"),
        ("16.7%", "0.16", "16%"),
        ("1,200", "1500", "1,500"),
        ("21.5%", "0.1980", "19.8%"),
        ("37.69", "-36.123", "36.12"),
        ("0.45", "0.4551", "0.46"),
    ],
)
def test_suggest_keeps_the_way_the_prose_was_written(prose, out, expected):
    p, o = one(prose), one(out)
    stored = {"32.9": "32.922", "16.7%": "0.16666", "1,200": "1200", "21.5%": "0.2150"}
    anchor = agree(p, one(stored.get(prose, prose if prose != "37.69" else "-37.691")))
    assert anchor is not None
    assert suggest(p, o, anchor) == expected


def test_format_like_keeps_grouping_and_percent():
    assert format_like(one("1,200"), Decimal("4075")) == "4,075"
    assert format_like(one("14.5%"), Decimal("19.84")) == "19.8%"


@pytest.mark.parametrize(
    "text", ["commit 12e3456", "1.5e400", "2.5 × 10^400", "run 7e12345678", "10^9999999"]
)
def test_scan_drops_tokens_with_absurd_exponents(text):
    assert raws(text) == []


def test_scan_keeps_large_and_small_ordinary_numbers():
    assert one("6.02e23").value == Decimal("6.02e23")
    assert one("1e-300").value == Decimal("1e-300")
    assert len(str(one("9" * 400).value)) == 400


def test_a_number_before_the_word_may_is_not_a_date():
    text = "Of these, 30 may be late, as on 30 May 2021 and May 4."
    assert [n.raw for n in scan(text, mask_common(text))] == ["30"]


def test_still_agrees_rejects_a_sign_flip():
    prose = one("5.2")
    anchor = agree(prose, one("5.2"))
    assert anchor is not None
    assert not still_agrees(prose, one("-5.2"), anchor)
    drop = agree(prose, one("-5.2"))
    assert drop is not None and still_agrees(prose, one("-5.21"), drop)


def test_an_exponent_too_long_for_an_integer_is_dropped():
    assert raws("1e" + "9" * 5000) == []
    assert raws("10^" + "9" * 5000) == []


def test_terminal_escape_sequences_are_not_numbers():
    text = "Title \x1b]0;TITLE 7\x07\x1b[2J and \x1b[31mred 12.5\x1b[0m."
    assert [n.raw for n in scan(text, mask_common(text))] == ["12.5"]


def test_printable_writes_control_characters_out():
    assert printable("a\x1b[31mb\x07\tc\nd") == "a\\x1b[31mb\\x07\tc\nd"
    assert printable("plain × ⁻⁵") == "plain × ⁻⁵"
