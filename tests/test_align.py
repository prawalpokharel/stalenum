from __future__ import annotations

import pytest

from conftest import stream
from stalenum.align import align, drift
from stalenum.outputs import view


def views(old: str, new: str):
    return view([stream(old)]), view([stream(new)])


def paired(old: str, new: str) -> list[tuple[str, str]]:
    a, b = views(old, new)
    pairs = align(a, b)
    return [(a.numbers[i].raw, b.numbers[j].raw) for i, j in sorted(pairs.old_to_new.items())]


def test_same_text_pairs_by_position():
    assert paired("mean: 4.97\nsd: 1.25\n", "mean: 5.03\nsd: 1.31\n") == [
        ("4.97", "5.03"),
        ("1.25", "1.31"),
    ]
    a, b = views("mean: 4.97\n", "mean:   5.03\n")
    assert not align(a, b).text_changed


def test_an_inserted_line_does_not_shift_the_pairs():
    old = "apples 1250\nplums 4020\ntotal 5270\n"
    new = "apples 1250\npears 310\nplums 4075\ntotal 5635\n"
    assert paired(old, new) == [("1250", "1250"), ("4020", "4075"), ("5270", "5635")]


def test_a_removed_line_leaves_its_number_unpaired():
    old = "a 1.5\nb 2.5\nc 3.5\n"
    new = "a 1.5\nc 3.75\n"
    a, b = views(old, new)
    pairs = align(a, b)
    assert pairs.text_changed
    assert pairs.old_to_new == {0: 0, 2: 1}


def test_a_reworded_line_is_paired_word_by_word():
    assert paired("mean of 200 values: 4.97\n", "the mean of 500 samples is 5.03\n") == [
        ("200", "500"),
        ("4.97", "5.03"),
    ]


def test_rule_length_does_not_count_as_a_change():
    a, b = views("----------\nn 12\n", "-------------\nn 15\n")
    assert not align(a, b).text_changed


def test_drift_ignores_changes_inside_the_tolerance():
    a, b = views("x 0.30000000000000004\ny 2.5\n", "x 0.3\ny 2.5\n")
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert d.changed == 0 and d.status == "same"
    d = drift(a, b, align(a, b), rtol=0, atol=0)
    assert d.changed == 1


def test_drift_counts_and_measures_changes():
    a, b = views("a 100\nb 2.5\nc 7\n", "a 110\nb 2.5\nc 7\n")
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert (d.numbers, d.paired, d.changed) == (3, 3, 1)
    assert abs(d.max_rel_change - 10 / 110) < 1e-12
    assert d.examples == [("100", "110")]
    assert d.status == "numbers changed"


def test_drift_reports_structure_changes():
    a, b = views("a 1.5\n", "a 1.5\nb 2.5\n")
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert d.changed == 0 and d.unpaired_new == 1
    assert d.status == "structure changed"


def test_drift_text_only_change():
    a, b = views("mean 4.5\n", "average 4.5\n")
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert d.status == "text changed"


def test_rows_of_numbers_are_matched_by_their_first_number():
    old = "2019 11.5\n2020 22.5\n2021 33.5\n"
    new = "2018 9.5\n2019 11.5\n2020 22.5\n2021 33.5\n"
    a, b = views(old, new)
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert (d.changed, d.unpaired_old, d.unpaired_new) == (0, 0, 2)
    assert d.status == "structure changed"


def test_rows_of_numbers_that_slid_by_one_are_not_compared_across_rows():
    assert paired("2019 11.5\n2020 22.5\n", "2020 22.5\n2021 30.5\n") == [
        ("2020", "2020"),
        ("22.5", "22.5"),
    ]


def test_rows_of_numbers_whose_values_all_changed_still_pair_by_position():
    assert paired("0.31 0.52\n0.12 0.90\n", "0.35 0.52\n0.18 0.90\n") == [
        ("0.31", "0.35"),
        ("0.52", "0.52"),
        ("0.12", "0.18"),
        ("0.90", "0.90"),
    ]
    a, b = views("0.31 0.52\n0.12 0.90\n", "0.35 0.52\n0.18 0.90\n")
    assert not align(a, b).text_changed


def log(lines: int, **changes: str) -> str:
    rows = [f"step {n} loss 0.{1000 + n}" for n in range(lines)]
    for at, text in changes.items():
        rows[int(at[1:])] = text
    return "\n".join(rows) + "\n"


def test_a_long_log_with_one_new_line_is_aligned_from_both_ends():
    old = log(6000)
    rows = log(6000, _4000="step 4000 loss 0.9999").split("\n")
    rows.insert(2500, "checkpoint 17 saved")
    a, b = views(old, "\n".join(rows))
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert (d.paired, d.changed, d.unpaired_old, d.unpaired_new) == (12000, 1, 0, 1)
    assert d.examples == [("0.5000", "0.9999")]


@pytest.fixture
def no_long_matching(monkeypatch):
    """Fail if difflib is handed sequences long enough for its cost to matter."""
    from difflib import SequenceMatcher

    def guarded(junk, a, b, **kwargs):
        assert len(a) * len(b) <= 1_000_000, "too long to be matched by difflib"
        return SequenceMatcher(junk, a, b, **kwargs)

    monkeypatch.setattr("stalenum.align.SequenceMatcher", guarded)


def test_a_long_log_in_two_wordings_is_walked_once(no_long_matching):
    def rows(count, first, last):
        middle = [f"loss {n}.5" if n % 2 else f"acc {n}.25 rate {n}.75" for n in range(count)]
        return "\n".join([first, *middle, last])

    a, b = views(rows(3000, "start", "end"), rows(3001, "begin", "finish"))
    found = align(a, b)
    assert len(a.numbers) == 4500 and len(found.old_to_new) == 4500
    assert all(i == j for i, j in found.old_to_new.items())


def test_a_long_log_with_lines_inserted_and_reworded_is_walked_once(no_long_matching):
    old = ["header 1.5"] + [f"alpha {n}.5" for n in range(3000)] + ["footer 2.5"]
    new = ["heading 1.5"] + [f"alpha {n}.5" for n in range(3000)] + ["foot 2.5"]
    new[1500:1500] = ["saved 77.5", "again 78.5"]  # two lines more
    new[700] = "beta 999.5"  # one line reworded
    del new[2500:2503]  # three lines fewer
    a, b = views("\n".join(old), "\n".join(new))
    found = align(a, b)
    assert len(found.old_to_new) == len(a.numbers) - 3
    assert b.numbers[found.old_to_new[0]].raw == "1.5"
    assert b.numbers[found.old_to_new[700]].raw == "999.5"
    assert b.numbers[found.old_to_new[len(a.numbers) - 1]].raw == "2.5"
    assert b.numbers[found.old_to_new[2000]].raw == a.numbers[2000].raw


def test_two_long_outputs_with_nothing_in_common_stay_cheap(no_long_matching):
    old = "\n".join(f"alpha {n}.5" for n in range(1200))
    a, b = views(old, "\n".join(f"beta {n}.75 gamma" for n in range(1300)))
    found = align(a, b)
    assert len(found.old_to_new) == 1200 and found.old_to_new[5] == 5


def test_a_row_added_in_front_of_rows_worded_alike_shifts_nothing():
    rows = [f"item: {n}.5" for n in range(1, 6)]
    a, b = views("\n".join(rows), "\n".join(["item: 0.5", *rows]))
    found = align(a, b)
    assert found.old_to_new == {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
    d = drift(a, b, found, rtol=1e-6, atol=1e-12)
    assert (d.changed, d.unpaired_old, d.unpaired_new) == (0, 0, 1)


def test_a_row_added_among_many_rows_worded_alike_shifts_nothing(no_long_matching):
    rows = [f"value: {n / 7:.4f}" for n in range(40000)]
    a, b = views("\n".join(rows), "\n".join(["value: 9.9999", *rows]))
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert (d.paired, d.changed, d.unpaired_new) == (40000, 0, 1)
    rows.insert(20000, "value: 9.9999")
    a, b = views("\n".join(rows[:20000] + rows[20001:]), "\n".join(rows))
    d = drift(a, b, align(a, b), rtol=1e-6, atol=1e-12)
    assert (d.paired, d.changed, d.unpaired_new) == (40000, 0, 1)


def test_unchanged_lines_hold_changed_ones_in_place():
    old = ["run a", "x: 1.5", "x: 2.5", "x: 3.5", "x: 4.5", "x: 5.5", "x: 6.5", "done"]
    new = ["run b", "x: 1.5", "x: 2.5", "x: 3.5", "x: 9.9", "x: 4.5", "x: 5.5", "x: 6.5", "end"]
    a, b = views("\n".join(old), "\n".join(new))
    found = align(a, b)
    assert [b.numbers[found.old_to_new[i]].raw for i in range(6)] == [
        "1.5",
        "2.5",
        "3.5",
        "4.5",
        "5.5",
        "6.5",
    ]


def test_rows_worded_alike_whose_values_all_changed_are_paired_in_order():
    a, b = views("x: 1.5\nx: 2.5\nx: 3.5", "x: 1.6\nx: 2.6\nx: 3.6\nx: 4.6")
    assert align(a, b).old_to_new == {0: 0, 1: 1, 2: 2}


def test_one_unchanged_row_that_each_output_prints_once_is_trusted():
    a, b = views(
        "\n".join(f"item: {v}" for v in (1.5, 2.5, 3.5, 4.5, 5.5)),
        "\n".join(f"item: {v}" for v in (0.5, 1.5, 2.9, 3.5, 4.5, 5.5)),
    )
    found = align(a, b)
    assert found.old_to_new == {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
    d = drift(a, b, found, rtol=1e-6, atol=1e-12)
    assert (d.changed, d.unpaired_new, d.examples) == (1, 1, [("2.5", "2.9")])


def test_one_unchanged_row_that_is_printed_twice_is_not_trusted():
    a, b = views(
        "\n".join(f"x: {v}" for v in (2.5, 1.5, 1.5, 3.5)),
        "\n".join(f"x: {v}" for v in (9.9, 1.5, 7.7, 8.8)),
    )
    assert align(a, b).old_to_new == {0: 0, 1: 1, 2: 2, 3: 3}


def test_a_row_printed_once_holds_a_long_output_in_place(no_long_matching):
    old = [f"{1001 + k}.25" for k in range(1100)]
    new = ["1000.25", *old]
    new[2] = "1002.75"
    new[-1] = "9999.25"
    a, b = views("\n".join(old), "\n".join(new))
    found = align(a, b)
    assert [found.old_to_new[i] for i in range(3)] == [1, 2, 3]
    d = drift(a, b, found, rtol=1e-6, atol=1e-12)
    assert (d.changed, d.unpaired_new) == (2, 1)
    assert d.examples[:2] == [("1002.25", "1002.75"), ("2100.25", "9999.25")]


def test_a_value_printed_twice_does_not_hold_a_long_output_in_place(no_long_matching):
    old = ["x 1.5", "x 1.5", *[f"y {k}.25" for k in range(1100)]]
    new = ["x 9.5", "x 1.5", "x 7.5", *[f"y {k}.25" for k in range(1100)]]
    new[-1] = "y 9999.25"
    a, b = views("\n".join(old), "\n".join(new))
    found = align(a, b)
    assert (found.old_to_new[0], found.old_to_new[1]) == (0, 1)
