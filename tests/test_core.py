"""The anchored rule, on notebooks built in memory with two versions of the outputs."""

from __future__ import annotations

from conftest import error, notebook, outputs_of, stream, with_outputs
from stalenum.core import Options, analyze


def judge(nb, *fresh, opts=None):
    new = with_outputs(nb, *fresh) if fresh else None
    findings, drifts, errors, counts = analyze(nb, outputs_of(nb), new, opts)
    return findings, drifts, errors, counts


def kinds(nb, *fresh, opts=None):
    return [(f.prose, f.kind) for f in judge(nb, *fresh, opts=opts)[0]]


def test_stale_when_the_matched_output_number_moved():
    nb = notebook(("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    (found,) = judge(nb, "mean: 5.03\n")[0]
    assert found.kind == "stale"
    assert (found.cell, found.line, found.source_cell) == (2, 1, 1)
    assert (found.stored, found.fresh, found.suggestion) == ("4.97", "5.03", "5.03")


def test_verified_when_the_output_is_unchanged():
    nb = notebook(("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    assert kinds(nb, "mean: 4.97\n") == [("4.97", "verified")]


def test_verified_when_the_change_is_below_the_typed_precision():
    nb = notebook(("print(m)", stream("mean: 4.9712\n")), "The mean is 4.97.")
    assert kinds(nb, "mean: 4.9688\n") == [("4.97", "verified")]
    drifts = judge(nb, "mean: 4.9688\n")[1]
    assert len(drifts) == 1 and drifts[0].changed == 1


def test_untraceable_numbers_are_never_flagged():
    nb = notebook(("print(m)", stream("mean: 4.97\n")), "We wanted at least 45.5 and a 95% level.")
    assert kinds(nb, "mean: 5.03\n") == [("45.5", "untraceable"), ("95%", "untraceable")]


def test_a_number_that_moved_elsewhere_in_the_output_is_not_stale():
    nb = notebook(("print(t)", stream("a 12.5\nb 30.25\n")), "Group a scores 12.5.")
    assert kinds(nb, "b 30.25\na 12.5\n") == [("12.5", "verified")]


def test_a_number_that_now_stands_for_something_else_is_ambiguous():
    nb = notebook(("print(t)", stream("train: 800\ntest: 200\n")), "We trained on 800 rows.")
    (found,) = judge(nb, "train: 1000\ntest: 800\n")[0]
    assert found.kind == "ambiguous" and found.fresh == "1000"


def test_a_number_that_moved_to_another_cell_is_ambiguous():
    nb = notebook(
        ("print(a)", stream("n 120\nmean 4.97\n")),
        ("print(b)",),
        "The mean is 4.97 over 120 rows.",
    )
    new = {0: [stream("n 120\n")], 1: [stream("mean 4.97\n")]}
    findings, _, _, _ = analyze(nb, outputs_of(nb), new)
    assert [(f.prose, f.kind) for f in findings] == [("4.97", "ambiguous"), ("120", "verified")]
    assert "cell 2 now prints 4.97" in findings[0].note


def test_a_sign_flip_is_stale():
    nb = notebook(("print(p)", stream("5.2\n")), "The profit rose by 5.2.")
    assert kinds(nb, "-5.2\n") == [("5.2", "stale")]


def test_prose_with_more_digits_than_the_stored_output_is_held_to_them():
    nb = notebook(("print(r)", stream("0.5\n")), "The ratio is 0.50.")
    (found,) = judge(nb, "0.54\n")[0]
    assert (found.kind, found.suggestion) == ("stale", "0.54")
    assert kinds(nb, "0.50\n") == [("0.50", "verified")]


def test_fewer_digits_from_the_same_code_are_trailing_zeros_dropped():
    nb = notebook(
        ("print('dropout:', d)\nprint('error rate:', round(e, 2))", stream("0.25\n0.45\n")),
        "We use dropout 0.25 and the error rate is 0.45.",
    )
    first, second = judge(nb, "0.3\n0.5\n")[0]
    assert (first.kind, first.fresh, first.suggestion) == ("stale", "0.3", "0.30")
    assert (second.kind, second.fresh, second.suggestion) == ("stale", "0.5", "0.50")
    assert second.note == "0.5 is read as 0.50"
    nb = notebook(("print(share)", stream("0.16666666666666666\n")), "About 16.7% were late.")
    (found,) = judge(nb, "0.16\n")[0]
    assert (found.kind, found.suggestion, found.note) == ("stale", "16.0%", None)
    nb = notebook(("print(m)", stream("32.922\n")), "The mean is 32.92.")
    assert kinds(nb, "32.9\n") == [("32.92", "stale")]
    assert kinds(nb, "32.8\n") == [("32.92", "stale")]


def test_fewer_digits_still_verify_prose_that_agrees_with_them():
    nb = notebook(("print(m)", stream("0.523\n")), "About 0.52 of them, 52.3% to be exact.")
    assert kinds(nb, "0.52\n") == [("0.52", "verified"), ("52.3%", "stale")]
    nb = notebook(("print(m)", stream("12.50\n")), "The mean is 12.5.")
    assert kinds(nb, "12.5\n") == [("12.5", "verified")]


def test_fewer_digits_from_edited_code_cannot_be_judged():
    nb = notebook(("print(round(m, 1))", stream("32.922\n")), "The mean is 32.92.")
    old, new = outputs_of(nb), with_outputs(nb, "32.9\n")
    (found,) = analyze(nb, old, new, history=True, code_changed=True)[0]
    assert found.kind == "unchecked" and "fewer digits" in found.note
    (found,) = analyze(nb, old, with_outputs(nb, "32.8\n"), history=True, code_changed=True)[0]
    assert (found.kind, found.suggestion) == ("stale", "32.8")


def test_the_same_value_elsewhere_in_the_output_does_not_verify_a_changed_one():
    table = "region orders mean\neast 60 50.06\nnorth 71 55.12\nwest 60 60.30\n"
    nb = notebook(("print(table)", stream(table)), "The east has 60 orders.")
    fresh = "region orders mean\neast 66 47.38\nnorth 71 55.12\nwest 60 60.30\n"
    (found,) = judge(nb, fresh)[0]
    assert (found.kind, found.stored, found.fresh) == ("ambiguous", "60", "66")
    assert found.note == "the fresh output still prints 60 elsewhere"
    assert kinds(nb, table) == [("60", "verified")]


def test_more_digits_of_the_same_value_is_not_stale():
    nb = notebook(("print(e)", stream("14.635\n")), "The error is 14.63.")
    (found,) = judge(nb, "14.6352\n")[0]
    assert found.kind == "verified"
    assert found.note == "same value, more digits"


def test_prose_that_matches_only_the_fresh_output_is_an_old_stored_output():
    nb = notebook(("print(n)", stream("count: 64 rate: 0.141\n")), "We find 62 cases, or 14.5%.")
    found = judge(nb, "count: 62 rate: 0.145\n")[0]
    assert [(f.prose, f.kind) for f in found] == [("62", "stale-output"), ("14.5%", "stale-output")]
    assert [(f.stored, f.fresh) for f in found] == [("64", "62"), ("0.141", "0.145")]


def test_fresh_only_match_without_a_stored_output_is_verified():
    nb = notebook(("print(n)",), "We find 62.5 cases.")
    (found,) = judge(nb, "count: 62.5\n")[0]
    assert found.kind == "verified"
    assert found.note == "matches the fresh output only"


def test_ambiguous_when_another_cell_still_prints_the_number():
    nb = notebook(
        ("print(a)", stream("rows: 1200\n")),
        ("print(b)", stream("kept: 1200\n")),
        "We keep 1200 rows.",
    )
    (found,) = judge(nb, "rows: 1200\n", "kept: 1100\n")[0]
    assert found.kind == "ambiguous"
    assert found.source_cell == 2 and "cell 1" in found.note


def test_the_nearest_cell_before_the_prose_is_preferred():
    nb = notebook(
        ("print(a)", stream("total: 1200\n")),
        ("print(b)", stream("total: 1200\n")),
        "The total is 1200.",
        ("print(c)", stream("total: 1200\n")),
    )
    (found,) = judge(nb, "total: 1200\n", "total: 1200\n", "total: 1200\n")[0]
    assert found.source_cell == 2


def test_unchecked_when_the_cell_fails_on_rerun():
    nb = notebook(("load()", stream("rows: 365\n")), "The file has 365 rows.")
    new = {0: [error("FileNotFoundError", "gone")]}
    findings, drifts, errors, _ = analyze(nb, outputs_of(nb), new)
    assert [(f.prose, f.kind) for f in findings] == [("365", "unchecked")]
    assert drifts == []
    assert [(e.cell, e.name) for e in errors] == [(1, "FileNotFoundError")]


def test_an_error_that_was_already_stored_is_not_reported():
    nb = notebook(("int('x')", error("ValueError", "bad")), "Nothing to check.")
    _, _, errors, _ = analyze(nb, outputs_of(nb), {0: [error("ValueError", "bad")]})
    assert errors == []


def test_unchecked_when_the_fresh_output_is_empty():
    nb = notebook(("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    assert kinds(nb, None) == [("4.97", "unchecked")]


def test_one_digit_numbers_are_skipped_by_default():
    nb = notebook(("print(k)", stream("5\n")), "We use 5 folds.")
    findings, _, _, counts = judge(nb, "7\n")
    assert findings == [] and counts["skipped"] == 1
    assert kinds(nb, "7\n", opts=Options(min_digits=1)) == [("5", "stale")]


def test_two_digit_numbers_only_match_nearby_cells():
    filler = [(f"print({n})", stream("ok\n")) for n in range(3)]
    nb = notebook(("print(n)", stream("n = 42\n")), *filler, "There are 42 of them.")
    fresh = ("n = 57\n", "ok\n", "ok\n", "ok\n")
    assert kinds(nb, *fresh) == [("42", "untraceable")]
    assert kinds(nb, *fresh, opts=Options(window=0)) == [("42", "stale")]


def test_four_digit_numbers_match_anywhere_in_the_notebook():
    filler = [(f"print({n})", stream("ok\n")) for n in range(6)]
    nb = notebook(("print(n)", stream("n = 42.17\n")), *filler, "The value is 42.17.")
    assert kinds(nb, "n = 57.31\n", *["ok\n"] * 6) == [("42.17", "stale")]


def test_two_digit_numbers_do_not_match_a_large_table():
    table = " ".join(str(n) for n in range(100, 160)) + " 42\n"
    nb = notebook(("print(t)", stream(table)), "There are 42 of them.")
    assert kinds(nb, table.replace(" 42", " 57")) == [("42", "untraceable")]


def test_near_misses_are_opt_in():
    nb = notebook(("print(m)", stream("mean: 4.971\n")), "The mean is 4.87.")
    assert kinds(nb, "mean: 4.971\n") == [("4.87", "untraceable")]
    (found,) = judge(nb, "mean: 4.971\n", opts=Options(near=True))[0]
    assert found.kind == "near" and found.source_cell == 1


def test_without_a_fresh_run_numbers_are_only_matched():
    nb = notebook(("print(m)", stream("mean: 4.97\n")), "The mean is 4.97, not 7.25.")
    findings, drifts, errors, _ = judge(nb)
    assert [(f.prose, f.kind) for f in findings] == [("4.97", "matched"), ("7.25", "untraceable")]
    assert drifts == [] and errors == []


def test_ignored_cells_are_neither_checked_nor_used():
    nb = notebook(("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.", "Again 4.97.")
    nb.cells[0].tags.append("stalenum-ignore")
    nb.cells[2].tags.append("stalenum-ignore")
    findings, drifts, _, _ = judge(nb, "mean: 5.03\n")
    assert [(f.cell, f.kind) for f in findings] == [(2, "untraceable")]
    assert drifts == []


def test_drift_is_reported_for_cells_no_prose_refers_to():
    nb = notebook(("print(a)", stream("loss 0.3125\n")), ("print(b)", stream("acc 0.875\n")))
    findings, drifts, _, counts = judge(nb, "loss 0.2891\n", "acc 0.875\n")
    assert findings == []
    assert [(d.cell, d.changed, d.examples) for d in drifts] == [(1, 1, [("0.3125", "0.2891")])]
    assert counts["code_cells"] == 2


def test_drift_tolerance_is_an_option():
    nb = notebook(("print(a)", stream("loss 0.3125\n")))
    assert judge(nb, "loss 0.3126\n")[1]
    assert judge(nb, "loss 0.3126\n", opts=Options(rtol=1e-2))[1] == []


def test_percent_prose_follows_a_fraction_output():
    nb = notebook(("print(r)", stream("0.1451612903\n")), "That is 14.5% of customers.")
    (found,) = judge(nb, "0.1290322581\n")[0]
    assert found.kind == "stale" and found.suggestion == "12.9%"


def test_findings_serialise_without_empty_fields():
    nb = notebook(("print(m)", stream("mean: 4.97\n")), "The mean is 4.97 and 7.25.")
    stale, loose = (f.to_dict() for f in judge(nb, "mean: 5.03\n")[0])
    assert stale["kind"] == "stale" and stale["suggestion"] == "5.03"
    assert "stored" not in loose and "suggestion" not in loose


def test_a_parameter_that_its_own_simulation_rounds_to_is_not_stale():
    source = "props = [0.25, 0.5, .25]\nsample_proportions(300, props)"
    nb = notebook(
        "Each plant is red with chance 25% and pink with chance 50%.",
        (source, stream("array([0.24333333, 0.50333333, 0.25333333])\n")),
    )
    found = judge(nb, "array([0.27333333, 0.53, 0.19666667])\n")[0]
    assert [(f.prose, f.kind) for f in found] == [("25%", "ambiguous"), ("50%", "ambiguous")]
    assert "may state an input" in found[0].note


def test_a_number_the_code_prints_exactly_is_stale_even_if_the_code_also_has_it():
    nb = notebook(("limit = 30\nprint(share)", stream("0.30\n")), "In all 30% are above it.")
    assert kinds(nb, "0.25\n") == [("30%", "stale")]


def simulation(*before, source="print('estimate:', round(wins / n, 4))"):
    return notebook(
        *before,
        (source, stream("estimate: 0.2533\n")),
        "Each trial succeeds with chance 25%.",
    )


def test_a_parameter_set_in_the_cell_before_is_an_input_too():
    nb = simulation(("p = 0.25\nn = 300",))
    (found,) = analyze(nb, outputs_of(nb), {0: [], 1: [stream("estimate: 0.2433\n")]})[0]
    assert found.kind == "ambiguous"
    assert "the code of cell 1 has 0.25" in found.note


def test_a_parameter_further_back_than_the_search_reaches_does_not_count():
    filler = [(f"x{n} = 'a'",) for n in range(3)]
    nb = simulation(("p = 0.25\nn = 300",), *filler)
    new = {i: [] for i in range(4)} | {4: [stream("estimate: 0.2433\n")]}
    (found,) = analyze(nb, outputs_of(nb), new)[0]
    assert found.kind == "stale"


def test_a_literal_in_another_unit_does_not_explain_the_number():
    nb = notebook(
        ("months = 12\nprint(rate)", stream("0.1234\n")),
        "The rate is 12% a year.",
    )
    (found,) = judge(nb, "0.1534\n")[0]
    assert (found.kind, found.suggestion) == ("stale", "15%")


def test_a_fraction_in_the_code_explains_an_output_printed_as_a_percentage():
    nb = notebook(
        ('p = 0.25\nprint(f"{wins / n:.2%}")', stream("25.33%\n")),
        "Each trial succeeds with chance 25%.",
    )
    assert kinds(nb, "27.33%\n") == [("25%", "ambiguous")]
    nb = notebook(
        ('months = 12\nprint(f"{wins / n:.2%}")', stream("25.33%\n")),
        "About 25% of trials succeed.",
    )
    assert kinds(nb, "31.67%\n") == [("25%", "stale")]


def test_a_stored_error_is_worded_for_the_mode():
    nb = notebook(("load()", stream("rows: 365\n")), "The file has 365 rows.")
    new = {0: [error("FileNotFoundError", "gone")]}
    (rerun,) = analyze(nb, outputs_of(nb), new)[0]
    assert rerun.note == "FileNotFoundError was raised when re-run"
    (stored,) = analyze(nb, outputs_of(nb), new, history=True)[0]
    assert stored.note == "FileNotFoundError is now an error"


SERIES = "orders    {}\nshare     {}\ndtype: float64\n"


def test_a_column_that_switched_to_scientific_notation_is_not_read_as_dropped_zeros():
    # pandas prints the whole column to 7 significant digits once one value is tiny.
    nb = notebook(
        ("print(s)", stream(SERIES.format("12345678.9", "0.5"))),
        "There were 12,345,679 orders.",
    )
    findings, drifts, _, _ = judge(nb, SERIES.format("1.234568e+07", "1.234560e-01"))
    (found,) = findings
    assert (found.kind, found.suggestion) == ("unchecked", None)
    assert "fewer digits" in found.note
    assert [d.changed for d in drifts] == [1]  # the share, not the orders
    # The same holds through a percent sign.
    nb = notebook(("print(share)", stream("0.1666666\n")), "About 16.7% were late.")
    assert kinds(nb, "1.7e-01\n") == [("16.7%", "unchecked")]
    assert kinds(nb, "2.1e-01\n") == [("16.7%", "stale")]


def test_a_number_that_crossed_a_power_of_ten_gets_no_digits_back():
    # "%.2g" keeps significant digits, so 1 after 0.95 can be 1.04.
    nb = notebook(("print(r)", stream("ratio 0.95\n")), "The ratio is 0.95.")
    (found,) = judge(nb, "ratio 1\n")[0]
    assert (found.kind, found.suggestion) == ("unchecked", None)
    nb = notebook(("print(r)", stream("rate 0.00987\n")), "The rate is 0.00987.")
    (found,) = judge(nb, "rate 0.0123\n")[0]
    assert (found.kind, found.suggestion, found.note) == ("stale", "0.0123", None)
    nb = notebook(("print(m)", stream("9.87\n")), "The mean is 9.87.")
    (found,) = judge(nb, "10.2\n")[0]
    assert (found.kind, found.suggestion, found.note) == ("stale", "10.2", None)
    nb = notebook(("print(m)", stream("0.45\n")), "The rate is 0.45.")
    (found,) = judge(nb, "0.0\n")[0]
    assert (found.kind, found.suggestion, found.note) == ("stale", "0.0", None)


def test_scientific_numbers_get_zeros_back_only_at_the_same_exponent():
    nb = notebook(("print(x)", stream("1.25e-05\n")), "The rate is 1.25 × 10^-5.")
    (found,) = judge(nb, "1.3e-05\n")[0]
    assert (found.kind, found.note) == ("stale", "1.3e-05 is read as 1.30e-05")
    nb = notebook(("print(x)", stream("9.87e-06\n")), "The rate is 9.87 × 10^-6.")
    (found,) = judge(nb, "1e-05\n")[0]
    assert found.kind == "unchecked"  # 9.87e-06 still rounds to it
    (found,) = judge(nb, "1.2e-05\n")[0]
    assert (found.kind, found.note) == ("stale", None)


def test_dropped_zeros_need_the_same_notation_and_leading_digit():
    from stalenum.numbers import dropped_zeros, scan

    def gained(stored, fresh):
        return dropped_zeros(scan(stored)[0], scan(fresh)[0])

    assert gained("0.45", "0.5") == 1
    assert gained("0.1666666", "0.16") == 5
    assert gained("32.922", "32.9") == 2
    assert gained("2.50", "3") == 2
    assert gained("1.25e-05", "1.3e-05") == 1
    assert gained("12345678.9", "1.234568e+07") == 0  # another notation
    assert gained("1.25e-05", "0.00001") == 0
    assert gained("9.87e-06", "1.2e-05") == 0  # another exponent
    assert gained("0.95", "1") == 0  # the leading digit moved up
    assert gained("1.25", "0.5") == 0  # and down
    assert gained("0.45", "0.0") == 0
    assert gained("0.5", "0.45") == 0  # more digits, nothing dropped
    assert gained("45.5%", "0.5") == 0


def test_zeros_are_put_back_the_way_the_number_was_printed():
    from stalenum.numbers import scan, with_zeros

    shown = {
        "0.5": "0.50",
        "3": "3.00",
        "1.3e-05": "1.30e-05",
        "-0.5": "-0.50",
        "1,234.5": "1,234.50",
    }
    for raw, want in shown.items():
        assert with_zeros(scan(f"x = {raw}")[0], len(want) - len(raw) - ("." not in raw)) == want


def test_a_lone_unchanged_row_holds_rows_worded_alike_in_place():
    rows = "".join(f"item: {v}\n" for v in (1.5, 2.5, 3.5, 4.5, 5.5))
    fresh = "".join(f"item: {v}\n" for v in (0.5, 1.5, 2.9, 3.5, 4.5, 5.5))
    nb = notebook(("show()", stream(rows)), "The first is 1.5 and the second is 2.5.")
    findings, drifts, _, _ = judge(nb, fresh)
    assert [(f.prose, f.kind, f.suggestion) for f in findings] == [
        ("1.5", "verified", None),
        ("2.5", "stale", "2.9"),
    ]
    assert [(d.changed, d.unpaired_fresh) for d in drifts] == [(1, 1)]
