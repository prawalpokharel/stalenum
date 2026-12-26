from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from conftest import FIXTURES, needs_kernel, notebook_dict, stream
from stalenum import __version__
from stalenum.check import Result
from stalenum.cli import main


def write(path, *cells):
    path.write_text(json.dumps(notebook_dict(*cells)), encoding="utf-8")
    return path


@pytest.fixture
def stale_pair(tmp_path):
    """A notebook whose stored output changed since an earlier copy of it."""
    old = write(tmp_path / "old.ipynb", ("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    new = write(tmp_path / "new.ipynb", ("print(m)", stream("mean: 5.03\n")), "The mean is 4.97.")
    return old, new


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_missing_path_is_exit_2(capsys):
    assert main(["check", "no-such-notebook.ipynb"]) == 2
    assert "no such file" in capsys.readouterr().err


def test_folder_without_notebooks_is_exit_2(tmp_path, capsys):
    assert main(["check", str(tmp_path)]) == 2
    assert "no notebooks found" in capsys.readouterr().err


def test_unreadable_notebook_is_exit_2(tmp_path, capsys):
    bad = tmp_path / "bad.ipynb"
    bad.write_text("{not json", encoding="utf-8")
    assert main(["check", "--no-exec", str(bad)]) == 2
    assert "bad.ipynb" in capsys.readouterr().out


def test_no_exec_is_clean_and_exit_0(capsys):
    assert main(["check", "--no-exec", str(FIXTURES / "edited.ipynb")]) == 0
    out = capsys.readouterr().out
    assert "6 numbers checked" in out and "STALE" not in out


def test_against_a_file_finds_the_stale_number(stale_pair, capsys):
    old, new = stale_pair
    assert main(["check", str(new), "--against", str(old), "--no-color"]) == 1
    out = capsys.readouterr().out
    assert "STALE" in out and "4.97" in out and "5.03" in out


def test_against_the_same_file_is_clean(stale_pair, capsys):
    old, _ = stale_pair
    assert main(["check", str(old), "--against", str(old)]) == 0


def test_fail_on_chooses_what_fails(stale_pair, tmp_path):
    old, new = stale_pair
    args = ["check", str(new), "--against", str(old), "-q"]
    assert main([*args, "--fail-on", "error"]) == 0
    assert main([*args, "--fail-on", "drift"]) == 1
    assert main([*args, "--fail-on", "stale"]) == 1
    loose = write(tmp_path / "loose.ipynb", ("print(m)", stream("mean: 4.97\n")), "Target 7.25.")
    assert main(["check", "--no-exec", str(loose)]) == 0
    assert main(["check", "--no-exec", str(loose), "--fail-on", "untraceable"]) == 1


def test_json_report_on_stdout(stale_pair, capsys):
    old, new = stale_pair
    assert main(["check", str(new), "--against", str(old), "--json", "-"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["stalenum"] == __version__
    assert doc["summary"]["notebooks"] == 1
    assert doc["summary"]["prose"] == {"stale": 1}
    (nb,) = doc["notebooks"]
    assert nb["mode"] == "baseline" and nb["baseline"] == str(old)
    (finding,) = nb["findings"]
    assert finding["kind"] == "stale"
    assert (finding["cell"], finding["line"], finding["source_cell"]) == (2, 1, 1)
    assert (finding["prose"], finding["stored"], finding["fresh"]) == ("4.97", "4.97", "5.03")
    assert finding["suggestion"] == "5.03"
    assert nb["drift"][0]["examples"] == [["4.97", "5.03"]]


def test_json_report_to_a_file_keeps_the_text_report(stale_pair, tmp_path, capsys):
    old, new = stale_pair
    target = tmp_path / "report.json"
    assert main(["check", str(new), "--against", str(old), "--json", str(target)]) == 1
    assert "STALE" in capsys.readouterr().out
    assert json.loads(target.read_text(encoding="utf-8"))["summary"]["prose"] == {"stale": 1}


def test_show_all_lists_untraceable_numbers(tmp_path, capsys):
    nb = write(tmp_path / "nb.ipynb", ("print(m)", stream("mean: 4.97\n")), "4.97 but not 7.25.")
    assert main(["check", "--no-exec", str(nb), "--no-color"]) == 0
    assert "7.25" not in capsys.readouterr().out
    assert main(["check", "--no-exec", str(nb), "--no-color", "--show", "all"]) == 0
    out = capsys.readouterr().out
    assert "7.25" in out and "no source" in out


def test_quiet_prints_nothing_for_clean_notebooks(tmp_path, capsys):
    nb = write(tmp_path / "nb.ipynb", ("print(m)", stream("mean: 4.97\n")), "The mean is 4.97.")
    assert main(["check", "--no-exec", "-q", str(nb)]) == 0
    assert capsys.readouterr().out == ""


def test_folders_are_searched_and_hidden_ones_skipped(tmp_path, capsys):
    write(tmp_path / "a.ipynb", "One 12.5.")
    (tmp_path / "sub").mkdir()
    write(tmp_path / "sub" / "b.ipynb", "Two 13.5.")
    (tmp_path / ".ipynb_checkpoints").mkdir()
    write(tmp_path / ".ipynb_checkpoints" / "a-checkpoint.ipynb", "Three 14.5.")
    assert main(["check", "--no-exec", str(tmp_path), "--json", "-"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [nb["path"] for nb in doc["notebooks"]] == [
        str(tmp_path / "a.ipynb"),
        str(tmp_path / "sub" / "b.ipynb"),
    ]


def test_bad_option_values_are_exit_2(tmp_path, capsys):
    nb = write(tmp_path / "nb.ipynb", "One 12.5.")
    assert main(["check", "--no-exec", str(nb), "--min-digits", "0"]) == 2
    with pytest.raises(SystemExit) as stop:
        main(["check", "--no-exec", str(nb), "--fail-on", "nonsense"])
    assert stop.value.code == 2


def test_module_entry_point():
    done = subprocess.run(
        [sys.executable, "-m", "stalenum", "--version"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0 and __version__ in done.stdout


@needs_kernel
@pytest.mark.kernel
def test_rerun_from_the_command_line(capsys):
    assert main(["check", str(FIXTURES / "seeded.ipynb"), "--no-color"]) == 0
    assert "8 numbers checked" in capsys.readouterr().out
    assert main(["check", str(FIXTURES / "edited.ipynb"), "--no-color"]) == 1
    out = capsys.readouterr().out
    assert out.count("STALE ") == 4 and "re-ran 3 code cells" in out


@needs_kernel
@pytest.mark.kernel
def test_an_error_on_rerun_fails_by_default(capsys):
    path = str(FIXTURES / "errors.ipynb")
    assert main(["check", path, "--no-color"]) == 1
    assert "FileNotFoundError" in capsys.readouterr().out
    assert main(["check", path, "--fail-on", "stale", "-q"]) == 0


@needs_kernel
@pytest.mark.kernel
def test_cells_run_in_the_folder_of_the_notebook(tmp_path, capsys):
    (tmp_path / "data.txt").write_text("41\n", encoding="utf-8")
    write(
        tmp_path / "nb.ipynb",
        ("print(int(open('data.txt').read()) + 1.5)", stream("42.5\n")),
        "The answer is 42.5.",
    )
    assert main(["check", str(tmp_path / "nb.ipynb")]) == 0
    assert "1 verified" in capsys.readouterr().out


def test_a_notebook_that_is_not_utf8_is_exit_2(tmp_path, capsys):
    bad = tmp_path / "latin.ipynb"
    bad.write_bytes('{"cells": [], "note": "caf\xe9"}'.encode("latin-1"))
    assert main(["check", "--no-exec", str(bad)]) == 2
    assert "not UTF-8" in capsys.readouterr().out


@pytest.mark.parametrize(
    "document",
    [
        {"cells": None},
        {"cells": ["text"]},
        {"cells": [{"cell_type": "code", "outputs": [3], "source": "x"}], "metadata": "none"},
        {"cells": [], "metadata": {"kernelspec": "python3"}},
    ],
)
def test_malformed_documents_never_raise(tmp_path, document):
    path = tmp_path / "odd.ipynb"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert main(["check", "--no-exec", str(path), "-q"]) in (0, 2)


def test_json_to_a_folder_that_does_not_exist_is_exit_2(stale_pair, tmp_path, capsys):
    old, new = stale_pair
    target = tmp_path / "missing" / "report.json"
    assert main(["check", str(new), "--against", str(old), "--json", str(target)]) == 2
    captured = capsys.readouterr()
    assert "could not write" in captured.err and "STALE" in captured.out


def test_an_internal_error_is_exit_2_and_not_a_finding(tmp_path, capsys, monkeypatch):
    nb = write(tmp_path / "nb.ipynb", "One 12.5.")

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("stalenum.cli.check_notebook", boom)
    assert main(["check", "--no-exec", str(nb)]) == 2
    assert "internal error" in capsys.readouterr().out


def test_prose_with_absurd_exponents_does_not_crash(tmp_path, capsys):
    nb = write(
        tmp_path / "nb.ipynb",
        ("print(m)", stream("mean: 32.922 run 7e12345678\n")),
        "Fixed in commit 12e3456; the mean is 32.9, not 1.5e400.",
    )
    assert main(["check", "--no-exec", str(nb), "--near"]) == 0
    assert "1 matching a stored output" in capsys.readouterr().out


@needs_kernel
@pytest.mark.kernel
def test_a_sparse_notebook_file_can_be_rerun(tmp_path, capsys):
    path = tmp_path / "sparse.ipynb"
    cells = [
        {"cell_type": "code", "source": "print(41 + 1.5)", "outputs": []},
        {"cell_type": "markdown", "source": "The answer is 42.5."},
    ]
    path.write_text(json.dumps({"cells": cells, "nbformat": 4}), encoding="utf-8")
    assert main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "1 verified" in out and "re-ran 1 code cell " in out
    assert "0 of 1 code cell changed" in out


SUPERSCRIPT = "The rate is 3.25 × 10⁻⁵ and the change is −1.5."


def test_a_stream_that_cannot_show_a_character_gets_an_escape(tmp_path):
    nb = write(tmp_path / "sup.ipynb", SUPERSCRIPT, ("print(m)", stream("3.25e-05 -1.5\n")))
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    for extra in (["--show", "all"], ["--json", "-"]):
        done = subprocess.run(
            [sys.executable, "-m", "stalenum", "check", "--no-exec", str(nb), *extra],
            capture_output=True,
            env=env,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert b"Traceback" not in done.stderr
        assert b"3.25" in done.stdout


def test_an_unexpected_error_anywhere_is_exit_2(tmp_path, capsys, monkeypatch):
    nb = write(tmp_path / "nb.ipynb", "One 12.5.")

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("stalenum.cli.render_text", boom)
    assert main(["check", "--no-exec", str(nb)]) == 2
    assert "internal error" in capsys.readouterr().err


def test_ctrl_c_is_exit_130_and_stops_the_run(tmp_path, capsys, monkeypatch):
    first = write(tmp_path / "a.ipynb", "One 12.5.")
    second = write(tmp_path / "b.ipynb", "Two 13.5.")
    seen = []

    def interrupted(path, **kwargs):
        seen.append(path)
        raise KeyboardInterrupt

    monkeypatch.setattr("stalenum.cli.check_notebook", interrupted)
    assert main(["check", "--no-exec", str(first), str(second)]) == 130
    assert seen == [first]
    assert "interrupted" in capsys.readouterr().err


def test_a_folder_scan_says_what_it_left_out(tmp_path, capsys):
    write(tmp_path / "a.ipynb", "One 12.5.")
    for folder in (".ipynb_checkpoints", "build"):
        (tmp_path / folder).mkdir()
        write(tmp_path / folder / "copy.ipynb", "Three 14.5.")
    assert main(["check", "--no-exec", str(tmp_path), "-q"]) == 0
    err = capsys.readouterr().err
    assert "skipped 2 notebooks in folders named .ipynb_checkpoints, build" in err
    assert main(["check", "--no-exec", str(tmp_path / "build"), "--json", "-"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["summary"]["notebooks"] == 1 and captured.err == ""


def test_control_characters_in_prose_are_written_out(tmp_path, capsys):
    nb = write(
        tmp_path / "ctl.ipynb",
        "Title \x1b]0;TITLE\x07\x1b[2J and \x1b[31mred 12.5\x1b[0m.",
        ("print(m)", stream("12.5\n")),
    )
    assert main(["check", "--no-exec", str(nb), "--show", "all", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out
    assert "\\x1b[31mred 12.5" in out
    assert "2 numbers" not in out and "1 number checked" in out


def test_input_that_cannot_be_parsed_is_reported_as_unreadable(tmp_path, capsys):
    deep = tmp_path / "deep.ipynb"
    deep.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    assert main(["check", "--no-exec", str(deep)]) == 2
    out = capsys.readouterr().out
    assert "nested too deeply" in out and "internal error" not in out
    big = write(
        tmp_path / "big.ipynb", "Big 1e" + "9" * 5000 + " and 12.5.", ("p", stream("12.5\n"))
    )
    assert main(["check", "--no-exec", str(big)]) == 0
    assert "1 matching a stored output" in capsys.readouterr().out


def test_a_new_stored_error_is_not_called_a_rerun(tmp_path, capsys):
    old = write(tmp_path / "old.ipynb", ("load()", stream("rows: 365\n")), "It has 365 rows.")
    failed = {"output_type": "error", "ename": "FileNotFoundError", "evalue": "x", "traceback": []}
    new = write(tmp_path / "new.ipynb", ("load()", failed), "It has 365 rows.")
    assert main(["check", str(new), "--against", str(old), "--no-color"]) == 1
    out = capsys.readouterr().out
    assert "errors in the stored outputs that the earlier version did not have" in out
    assert "re-run" not in out


SLEEPER = "import time\ntime.sleep(120)"
STUBBORN = (
    "import signal, time\n"
    "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
    "while True:\n"
    "    time.sleep(0.1)"
)


@needs_kernel
@pytest.mark.kernel
def test_a_cell_past_the_time_limit_is_interrupted_and_named(tmp_path, capsys):
    nb = write(
        tmp_path / "slow.ipynb",
        (SLEEPER, stream("done 41.5\n")),
        "It printed 41.5.",
        ("print(42.5)", stream("42.5\n")),
        "Then 42.5.",
    )
    assert main(["check", str(nb), "--timeout", "10", "--no-color"]) == 1
    out = capsys.readouterr().out
    assert "cell 1: TimeoutError: timed out after 10 s and was interrupted" in out
    assert "KeyboardInterrupt" not in out
    assert "1 unchecked" in out
    assert "re-ran 2 code cells" in out


def test_a_timed_out_cell_is_an_error_even_when_the_interrupt_left_no_output():
    from stalenum.execute import _mark_timed_out

    quiet = {"outputs": [{"output_type": "stream", "name": "stdout", "text": "half 41.5\n"}]}
    _mark_timed_out(quiet, 3)
    assert [o["output_type"] for o in quiet["outputs"]] == ["stream", "error"]
    assert quiet["outputs"][1]["ename"] == "TimeoutError"
    assert quiet["outputs"][1]["evalue"] == "timed out after 3 s and was interrupted"
    interrupted = {
        "outputs": [{"output_type": "error", "ename": "KeyboardInterrupt", "evalue": ""}]
    }
    _mark_timed_out(interrupted, 2.5)
    assert [o["ename"] for o in interrupted["outputs"]] == ["TimeoutError"]
    assert "2.5 s" in interrupted["outputs"][0]["evalue"]


def run_with_short_grace(*args, limit=420):
    """Run ``stalenum check`` in a process of its own, which is killed after ``limit`` seconds.

    A run that never ends then fails the test, where calling ``main`` here would hang it.
    The kernel is given 2 seconds after the interrupt, so the test does not wait for 15.
    """
    program = (
        "import sys, stalenum.execute as execute\n"
        "from stalenum.cli import main\n"
        "execute._GRACE = 2.0\n"
        "sys.exit(main(['check', *sys.argv[1:], '--no-color']))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", program, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=limit,
        check=False,
    )


@needs_kernel
@pytest.mark.kernel
def test_a_cell_that_ignores_the_interrupt_ends_the_run(tmp_path):
    nb = write(tmp_path / "stuck.ipynb", (STUBBORN,), "Nothing 12.5.", ("print(1)",))
    done = run_with_short_grace(nb, "--timeout", "3")
    assert done.returncode == 2, done.stderr
    assert "cell 1 timed out after 3 s, did not stop when interrupted" in done.stdout


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@needs_kernel
@pytest.mark.kernel
@pytest.mark.skipif(sys.platform == "win32", reason="needs sh and process groups")
def test_stopping_the_kernel_stops_what_its_cell_started(tmp_path):
    note = tmp_path / "child.pid"
    shell = f"trap '' INT; echo $$ > '{note}'; sleep 600"
    nb = write(tmp_path / "spawn.ipynb", (f"import os\nos.system({shell!r})",), "Nothing 12.5.")
    child = None
    try:
        done = run_with_short_grace(nb, "--timeout", "3")
        assert done.returncode == 2, done.stderr
        assert "its kernel was stopped" in done.stdout
        child = int(note.read_text())
        deadline = time.monotonic() + 30
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not alive(child), "the shell started by the cell outlived the kernel"
    finally:
        if child is None and note.exists():
            child = int(note.read_text())
        if child is not None and alive(child):
            os.kill(child, signal.SIGKILL)


def test_a_kernel_without_a_provisioner_still_gives_its_pid():
    from types import SimpleNamespace

    from stalenum.execute import _kernel_pid

    new = SimpleNamespace(km=SimpleNamespace(provisioner=SimpleNamespace(pid=41)))
    old = SimpleNamespace(km=SimpleNamespace(kernel=SimpleNamespace(pid=42)))
    assert (_kernel_pid(new), _kernel_pid(old)) == (41, 42)
    assert _kernel_pid(SimpleNamespace(km=None)) is None


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="needs process groups")
def test_the_whole_process_group_of_the_kernel_is_killed(tmp_path):
    from stalenum.execute import _stop_kernel

    note = tmp_path / "grandchild.pid"
    leader = subprocess.Popen(
        ["sh", "-c", f'sh -c \'trap "" INT; echo $$ > "{note}"; sleep 600\' & wait'],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60
        while not (note.exists() and note.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(0.05)
        grandchild = int(note.read_text())
        _stop_kernel(leader.pid)
        leader.wait(timeout=30)
        deadline = time.monotonic() + 30
        while alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not alive(grandchild)
    finally:
        with_group = getattr(os, "killpg", None)
        if leader.poll() is None and with_group is not None:
            with_group(leader.pid, signal.SIGKILL)


@needs_kernel
def test_ctrl_c_while_the_kernel_starts_is_exit_130(tmp_path, capsys, monkeypatch):
    import asyncio

    import nbclient

    def cancelled(self, *args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(nbclient.NotebookClient, "execute", cancelled)
    nb = write(tmp_path / "nb.ipynb", ("print(12.5)", stream("12.5\n")), "It is 12.5.")
    assert main(["check", str(nb)]) == 130
    captured = capsys.readouterr()
    assert "interrupted" in captured.err and "Traceback" not in captured.err


def test_after_an_interrupt_the_tasks_left_behind_are_not_reported(caplog):
    import asyncio
    import gc
    from types import SimpleNamespace

    from stalenum.execute import _interrupted

    async def watcher():
        raise AssertionError("the kernel client is gone")

    def leave_a_failed_task(silence):
        loop = asyncio.new_event_loop()
        try:
            client = SimpleNamespace(_async_cleanup_kernel_future=loop.create_future())
            task = loop.create_task(watcher())
            loop.run_until_complete(asyncio.sleep(0))
            if silence:
                assert _interrupted(client)
            del task
            gc.collect()
        finally:
            loop.close()

    with caplog.at_level("ERROR", logger="asyncio"):
        leave_a_failed_task(silence=False)
        assert "never retrieved" in caplog.text  # what asyncio does when left alone
        caplog.clear()
        leave_a_failed_task(silence=True)
        assert "never retrieved" not in caplog.text
    assert not _interrupted(SimpleNamespace())


class _Client:
    """Stands in for nbclient's NotebookClient, whose cleanup task Ctrl-C starts."""

    def __init__(self):
        self.km = object()
        self.finished = False

    async def cleanup(self, gate):
        try:
            await gate  # waiting for the kernel to stop
        finally:
            # nbclient's own cleanup of a client whose kernel manager is gone
            self.km.__class__  # noqa: B018
            self.finished = True


def test_after_an_interrupt_the_kernel_cleanup_is_run_to_its_end(monkeypatch):
    import asyncio
    import gc

    import stalenum.execute as execute

    def interrupt(stop_kernel, wait=1.0):
        monkeypatch.setattr(execute, "_CLEANUP_WAIT", wait, raising=False)
        unraisable = []
        monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
        loop = asyncio.new_event_loop()
        try:
            client = _Client()
            gate = loop.create_future()
            client._async_cleanup_kernel_future = loop.create_task(client.cleanup(gate))
            loop.run_until_complete(asyncio.sleep(0))  # the cleanup has started
            client.km = None  # the setup's own cleanup got there first
            if stop_kernel:
                loop.call_soon(gate.set_result, None)
            assert execute._interrupted(client)
            assert client._async_cleanup_kernel_future.done()
        finally:
            loop.close()
            del client
            gc.collect()
        return unraisable

    assert interrupt(stop_kernel=True) == []
    assert interrupt(stop_kernel=False, wait=0.2) == []  # a kernel that never stops


BAD_NUMBERS = [
    ("--timeout", "-1"),
    ("--timeout", "nan"),
    ("--timeout", "inf"),
    ("--timeout", "1e400"),
    ("--timeout", "2592001"),
    ("--rtol", "nan"),
    ("--rtol", "-1"),
    ("--rtol", "inf"),
    ("--atol", "-0.5"),
    ("--atol", "1e400"),
    ("--window", "-1"),
    ("--min-digits", "0"),
]


@pytest.mark.parametrize(("option", "value"), BAD_NUMBERS)
def test_a_number_out_of_range_is_refused_before_anything_runs(tmp_path, capsys, option, value):
    nb = write(tmp_path / "nb.ipynb", "One 12.5.")
    assert main(["check", str(nb), option, value]) == 2
    captured = capsys.readouterr()
    assert f"stalenum: {option} must be" in captured.err and captured.out == ""


def test_the_time_limit_is_handed_on_as_whole_seconds(tmp_path, monkeypatch):
    handed = []

    def fake(path, **options):
        handed.append(options["timeout"])
        return Result(path=str(path), mode="exec")

    monkeypatch.setattr("stalenum.cli.check_notebook", fake)
    nb = write(tmp_path / "nb.ipynb", "One 12.5.")
    for given in ("60", "60.0", "2.5", "0.001", "2592000", "0", "0.0"):
        assert main(["check", str(nb), "--timeout", given]) == 0
    assert handed == [60, 60, 3, 1, 2592000, None, None]
    assert all(type(value) is not float for value in handed)
    assert main(["check", str(nb)]) == 0 and handed[-1] == 600


def test_whole_seconds_is_what_the_kernel_client_takes():
    from stalenum.execute import whole_seconds

    given = [None, 0, 0.0, 600, 60.0, 2.5, 0.2, True]
    wanted = [None, None, None, 600, 60, 3, 1, TypeError]
    for value, want in zip(given, wanted, strict=True):
        if want is TypeError:
            with pytest.raises(TypeError):
                whole_seconds(value)
        else:
            assert whole_seconds(value) == want and type(whole_seconds(value)) is type(want)
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite number of seconds"):
            whole_seconds(value)
    with pytest.raises(TypeError):
        whole_seconds("60")


@needs_kernel
@pytest.mark.kernel
def test_a_time_limit_with_a_fraction_runs_the_notebook(tmp_path, monkeypatch, capsys):
    import nbclient

    limits = []
    real = nbclient.NotebookClient.execute

    def recording(self, *args, **kwargs):
        limits.append(self.timeout)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(nbclient.NotebookClient, "execute", recording)
    nb = write(tmp_path / "nb.ipynb", ("print(12.5)", stream("12.5\n")), "It is 12.5.")
    for given in ("60", "2.5"):
        assert main(["check", str(nb), "--timeout", given]) == 0, capsys.readouterr().out
    assert limits == [60, 3] and all(type(limit) is int for limit in limits)


def test_the_report_cannot_be_written_over_a_notebook(tmp_path, capsys):
    nb = write(tmp_path / "nb.ipynb", "One 12.5.", ("print(m)", stream("12.5\n")))
    before = nb.read_bytes()
    for target in (nb, tmp_path / "other.ipynb"):
        assert main(["check", "--no-exec", str(nb), "--json", str(target)]) == 2
        assert "would overwrite a file that is being read" in capsys.readouterr().err
    assert nb.read_bytes() == before and not (tmp_path / "other.ipynb").exists()
    assert main(["check", "--no-exec", str(nb), "--json", str(tmp_path / "report.json")]) == 0


def test_json_on_a_stream_that_is_not_utf8_is_still_json(tmp_path):
    nb = write(tmp_path / "sup.ipynb", SUPERSCRIPT, ("print(m)", stream("3.25e-05 -1.5\n")))
    for encoding in ("ascii", "cp1252", "utf-8"):
        done = subprocess.run(
            [sys.executable, "-m", "stalenum", "check", "--no-exec", str(nb), "--json", "-"],
            capture_output=True,
            env={**os.environ, "PYTHONIOENCODING": encoding},
            check=False,
        )
        assert done.returncode == 0, done.stderr
        report = json.loads(done.stdout.decode(encoding))
        assert [f["prose"] for f in report["notebooks"][0]["findings"]] == ["3.25 × 10⁻⁵", "−1.5"]


@needs_kernel
@pytest.mark.kernel
@pytest.mark.skipif(sys.platform == "win32", reason="sends SIGINT")
@pytest.mark.parametrize("sent", ["SIGINT", "SIGTERM"])
def test_ctrl_c_during_a_run_stops_everything(tmp_path, sent):
    marker = tmp_path / "started.txt"
    source = f"open({str(marker)!r}, 'w').close()\nimport time\ntime.sleep(300)"
    first = write(tmp_path / "a.ipynb", (source,), "One 12.5.")
    second = write(tmp_path / "b.ipynb", ("open('b-ran.txt', 'w').close()",), "Two 13.5.")
    process = subprocess.Popen(
        [sys.executable, "-m", "stalenum", "check", str(first), str(second)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=tmp_path,
    )
    try:
        deadline = time.monotonic() + 600  # a kernel can take minutes to start on a busy machine
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        assert marker.exists(), "the first notebook never started"
        process.send_signal(getattr(signal, sent))
        out, err = process.communicate(timeout=300)
    finally:
        process.kill()
    assert process.returncode == 130, (out, err)
    assert b"interrupted" in err and b"Traceback" not in err, err
    assert not (tmp_path / "b-ran.txt").exists()


def test_the_report_cannot_be_written_over_the_file_it_is_compared_with(tmp_path, capsys):
    nb = write(tmp_path / "nb.ipynb", "One 12.5.", ("print(m)", stream("12.5\n")))
    old = write(tmp_path / "old.json", "One 12.5.", ("print(m)", stream("12.5\n")))
    before = old.read_bytes()
    link = tmp_path / "same.json"
    os.link(old, link)
    for target in (old, link):
        assert main(["check", str(nb), "--against", str(old), "--json", str(target)]) == 2
        assert "would overwrite a file that is being read" in capsys.readouterr().err
    assert old.read_bytes() == before
    report = tmp_path / "report.json"
    assert main(["check", str(nb), "--against", str(old), "--json", str(report)]) == 0
    assert json.loads(report.read_text())["notebooks"][0]["mode"] == "baseline"


def test_the_kernel_is_cleaned_up_once_however_often_it_is_asked():
    import asyncio

    from stalenum.execute import _cleanup_once, _interrupted

    class Client:
        def __init__(self):
            self.km = object()
            self.runs = 0

        async def _async_cleanup_kernel(self):
            self.runs += 1
            await asyncio.sleep(0.05)
            assert self.km is not None, "cleaned up twice"
            self.km = None

    loop = asyncio.new_event_loop()
    try:
        client = Client()
        _cleanup_once(client)
        # Two Ctrl-C in a row, then nbclient's own cleanup at the end of the run.
        first = loop.create_task(client._async_cleanup_kernel())
        client._async_cleanup_kernel_future = loop.create_task(client._async_cleanup_kernel())
        loop.run_until_complete(asyncio.sleep(0))
        first.cancel()  # a cancelled request does not cancel the cleanup
        loop.run_until_complete(client._async_cleanup_kernel())
        assert _interrupted(client)
        assert client.runs == 1 and client.km is None
        assert all(task.done() for task in client._stalenum_cleanups)
        assert [t.exception() for t in client._stalenum_cleanups if not t.cancelled()] == [None] * 3
    finally:
        loop.close()


@needs_kernel
@pytest.mark.kernel
def test_stored_outputs_from_an_out_of_order_run_get_no_zeros_back(tmp_path, capsys):
    def notebook_with_counts(name, counts):
        doc = notebook_dict(
            ("P = 2",),
            ("print(round(0.123456, P))", stream("0.1235\n")),
            "The value is 0.1235.",
            ("P = 4",),
        )
        code = [cell for cell in doc["cells"] if cell["cell_type"] == "code"]
        for cell, count in zip(code, counts, strict=True):
            cell["execution_count"] = count
        path = tmp_path / name
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    # The print ran last, after P = 4, so 0.1235 was right. The fresh run prints 0.12.
    stored = notebook_with_counts("ooo.ipynb", [1, 3, 2])
    assert main(["check", str(stored), "--json", "-"]) == 0
    (found,) = json.loads(capsys.readouterr().out)["notebooks"][0]["findings"]
    assert (found["kind"], found.get("suggestion")) == ("unchecked", None)
    # Counts 1, 2, 3 say the print ran before P = 4, so its 0.1235 is now 0.12.
    fresh = notebook_with_counts("fresh.ipynb", [1, 2, 3])
    assert main(["check", str(fresh), "--json", "-"]) == 1
    (found,) = json.loads(capsys.readouterr().out)["notebooks"][0]["findings"]
    assert (found["kind"], found.get("suggestion")) == ("stale", "0.1200")
