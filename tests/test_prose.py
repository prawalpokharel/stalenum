from __future__ import annotations

import pytest

from stalenum.prose import extract, mask, window


def raws(text: str) -> list[str]:
    return [found.number.raw for found in extract(text)]


def test_plain_sentence():
    assert raws("The mean is 4.97 over 1,200 rows, or 12.5% of the data.") == [
        "4.97",
        "1,200",
        "12.5%",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Run `x = 42` first.",
        "```python\nprint(42)\n```",
        "~~~\n42\n~~~",
        "<!-- 42 -->",
        "See [the docs](https://example.org/v2/page-42).",
        "![chart 42](figures/chart42.png)",
        '<img src="plot.png" width="640" height="480">',
        "https://example.org/issues/1234",
        "As shown in [3] and [4, 5].",
        "A claim.[^12]",
        "## 3.2 Results",
        "1. first\n2. second\n10) tenth",
        "See Figure 3, Table 2.1 and Section 4.",
        "Steps 1-3 of Chapter 12, p. 280.",
        "In [12] and Out[12]",
        "Published in 2019 (Smith, 2021).",
        "Since 1998, during 2004 and in the 1990s.",
        "Smith et al. 2015 found it.",
        "$x_{12}$ and $y^{2}$ and $x_1$",
        "Released on 2024-03-04 at 10:45.",
        "Python 3.12 and version 2.1.4",
    ],
)
def test_digits_that_are_not_claims_are_masked(text):
    assert raws(text) == []


def test_link_text_is_still_read():
    assert raws("See [the 42 cases](https://example.org/a/7).") == ["42"]


def test_mask_keeps_length_and_line_breaks():
    text = "## 2 Title\n\n`code 5` and 7.5\n```\n9\n```\n"
    masked = mask(text)
    assert len(masked) == len(text)
    assert [i for i, c in enumerate(text) if c == "\n"] == [
        i for i, c in enumerate(masked) if c == "\n"
    ]


def test_line_numbers_and_context():
    found = extract("First line.\n\nThe error is 14.63 on the test set.")
    assert len(found) == 1
    assert found[0].line == 3
    context, at = found[0].context, found[0].at
    assert context[at : at + 5] == "14.63"


def test_emphasis_and_tables():
    assert raws("The value is **14.63** and _12.5_ too.") == ["14.63", "12.5"]
    assert raws("| a | b |\n|---|---|\n| 1.25 | 3.75 |") == ["1.25", "3.75"]


def test_ignore_on_the_same_line():
    assert raws("skip 38.2 <!-- stalenum: ignore -->\nkeep 41.7") == ["41.7"]


def test_ignore_alone_applies_to_the_next_line():
    assert raws("<!-- stalenum: ignore -->\nskip 38.2\nkeep 41.7") == ["41.7"]


def test_off_and_on():
    text = "keep 1.5\n<!-- stalenum: off -->\nskip 2.5\n\nskip 3.5\n<!-- stalenum: on -->\nkeep 4.5"
    assert raws(text) == ["1.5", "4.5"]


def test_ignore_cell():
    assert raws("keep? 1.5\n<!-- stalenum: ignore-cell -->\n2.5") == []


def test_window_centres_on_the_number():
    text = "a" * 100 + "12.5" + "b" * 100
    cut, at = window(text, 100, 4, 40)
    assert len(cut) <= 40
    assert cut[at : at + 4] == "12.5"
    assert cut.startswith("...") and cut.endswith("...")
    assert window("short 12.5", 6, 4, 40) == ("short 12.5", 6)


def test_a_longer_fence_is_not_closed_by_a_shorter_one():
    text = "````\n```\nprint(42.5)\n```\n````\nThe mean is 4.97."
    assert raws(text) == ["4.97"]


def test_a_fence_with_text_after_it_does_not_close_the_block():
    assert raws("```\n``` 42.5\n43.5\n```\nThen 4.97.") == ["4.97"]


def test_the_context_of_a_number_reads_only_the_text_around_it(monkeypatch):
    import stalenum.prose as prose

    longest = 0
    real = prose.printable

    def measured(text):
        nonlocal longest
        longest = max(longest, len(text))
        return real(text)

    monkeypatch.setattr(prose, "printable", measured)
    line = " ".join(f"{n}.25" for n in range(5000))
    found = prose.extract(line)
    assert len(found) == 5000 and longest <= 800
    middle = found[2500]
    assert middle.context[middle.at :].startswith("2500.25 2501.25")
    assert middle.context.startswith("...") and middle.context.endswith("...")
    short = prose.extract("The mean is 32.9 minutes.")[0]
    assert (short.context, short.at) == ("The mean is 32.9 minutes.", 12)
