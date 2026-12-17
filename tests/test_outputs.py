from __future__ import annotations

from conftest import error, result, stream
from stalenum.outputs import html_to_text, view


def raws(outputs: list[dict]) -> list[str]:
    return [n.raw for n in view(outputs).numbers]


def test_no_outputs():
    empty = view([])
    assert not empty.has_output and empty.numbers == []
    assert not view(None).has_output


def test_stdout_is_read_and_stderr_is_not():
    outputs = [
        stream("mean: 4.97\n"),
        {"output_type": "stream", "name": "stderr", "text": "warning 99.9\n"},
    ]
    assert raws(outputs) == ["4.97"]


def test_source_lists_are_joined():
    assert raws([{"output_type": "stream", "name": "stdout", "text": ["a 1.5\n", "b 2.5\n"]}]) == [
        "1.5",
        "2.5",
    ]


def test_plain_result_wins_over_html():
    out = result(
        "   n   mean\n0  3  73.25", **{"text/html": "<table><tr><td>999</td></tr></table>"}
    )
    assert raws([out]) == ["0", "3", "73.25"]


def test_html_is_used_when_the_plain_text_is_an_opaque_repr():
    html = (
        "<table><tr><th>region</th><th>mean</th></tr>"
        "<tr><th>north</th><td>73.25</td></tr><tr><th>south</th><td>67.08</td></tr></table>"
    )
    seen = view([result("<IPython.core.display.HTML object>", **{"text/html": html})])
    assert [n.raw for n in seen.numbers] == ["73.25", "67.08"]
    assert seen.text.splitlines() == ["region mean", "north 73.25", "south 67.08"]


def test_html_to_text_drops_scripts_styles_and_attributes():
    html = (
        '<style>td {width: 40px}</style><div class="c12"><p>total 5,635</p>'
        "<script>var x = 77;</script></div>"
    )
    assert html_to_text(html) == "total 5,635"


def test_figure_reprs_and_images_carry_no_numbers():
    figure = result("<Figure size 640x480 with 1 Axes>", **{"image/png": "iVBORw0KGgo="})
    assert raws([figure]) == []
    assert raws([result("[<matplotlib.lines.Line2D at 0x10f3a2b50>]")]) == []


def test_markdown_and_latex_results():
    assert raws([result("<IPython.core.display.Markdown object>", **{"text/markdown": "**4.5**"})])
    latex = result("<IPython.core.display.Math object>", **{"text/latex": r"$\bar x = 4.5$"})
    assert raws([latex]) == ["4.5"]


def test_errors_are_recorded_and_tracebacks_not_read():
    seen = view(
        [
            stream("before 1.5\n"),
            {
                "output_type": "error",
                "ename": "ValueError",
                "evalue": "bad value 42",
                "traceback": ["line 99"],
            },
        ]
    )
    assert seen.error == ("ValueError", "bad value 42")
    assert [n.raw for n in seen.numbers] == ["1.5"]
    assert view([error("KeyError", "x")]).error == ("KeyError", "x")


def test_ansi_colours_are_stripped():
    assert raws([stream("\x1b[31mloss 0.25\x1b[0m\n")]) == ["0.25"]


def test_carriage_returns_keep_the_last_redraw():
    assert raws([stream("step 1 loss 0.9\rstep 2 loss 0.5\rstep 3 loss 0.25\n")]) == ["3", "0.25"]


def test_timings_and_progress_bars_are_masked():
    text = (
        "CPU times: user 1.2 s, sys: 300 ms, total: 1.5 s\n"
        "Wall time: 1.61 s\n"
        "100%|##########| 50/50 [00:03<00:00, 14.2it/s]\n"
        "12.3 ms ± 1.1 ms per loop (mean ± std. dev. of 7 runs, 100 loops each)\n"
        "accuracy 0.875\n"
    )
    assert raws([stream(text)]) == ["0.875"]


def test_several_outputs_are_joined_in_order():
    assert raws([stream("a 1.5\n"), result("2.5"), stream("c 3.5\n")]) == ["1.5", "2.5", "3.5"]


def test_tuples_of_reprs_carry_no_numbers():
    assert raws([result("(<Figure size 640x480 with 1 Axes>, <Axes: >)")]) == []
    assert raws([result("(<Figure size 640x480 with 1 Axes>,)")]) == []


def test_malformed_outputs_are_skipped():
    outputs = ["not an output", {"output_type": "execute_result", "data": "x"}, stream("ok 1.5\n")]
    assert raws(outputs) == ["1.5"]


def test_nul_characters_do_not_reach_the_text():
    seen = view([stream("x\x00 = 5\ny = 12.5\n")])
    assert "\x00" not in seen.text
    assert [n.raw for n in seen.numbers] == ["5", "12.5"]
