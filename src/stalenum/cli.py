"""Command line: ``stalenum check``."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

from . import __version__
from .check import Result, check_notebook
from .core import Options
from .report import ALL_KINDS, DEFAULT_KINDS, render_text, to_json

_SKIP_DIRS = {
    "node_modules",
    "__pycache__",
    "site-packages",
    "_build",
    "build",
    "dist",
    "venv",
    "env",
}
_FAIL_KINDS = ("stale", "stale-output", "near", "ambiguous", "untraceable", "drift", "error")
# Thirty days. A longer limit is a typing mistake, and 0 already means no limit.
_MAX_TIMEOUT = 30 * 24 * 3600


def _check_numbers(args: argparse.Namespace) -> str | None:
    """Check every number from the command line once. Return what is wrong, or None.

    Afterwards ``args.timeout`` is what the library takes: whole seconds, or
    None for no limit.
    """
    if args.window is not None and args.window < 0:
        return "--window must be 0 or more"
    if args.min_digits < 1:
        return "--min-digits must be 1 or more"
    for name in ("rtol", "atol"):
        value = getattr(args, name)
        if not (math.isfinite(value) and value >= 0):
            return f"--{name} must be a finite number, 0 or more"
    if not (math.isfinite(args.timeout) and 0 <= args.timeout <= _MAX_TIMEOUT):
        return f"--timeout must be between 0 (no limit) and {_MAX_TIMEOUT} seconds"
    args.timeout = math.ceil(args.timeout) or None
    return None


def _kinds(allowed: tuple[str, ...], everything: bool = False):
    """An argparse type: a comma-separated list of kinds, or ``all``."""

    def parse(text: str) -> tuple[str, ...]:
        chosen: list[str] = []
        for word in text.replace(" ", "").split(","):
            if everything and word == "all":
                return allowed
            if word and word not in allowed:
                names = ", ".join(allowed) + (", all" if everything else "")
                raise argparse.ArgumentTypeError(f"unknown kind {word!r} (choose from {names})")
            if word:
                chosen.append(word)
        return tuple(dict.fromkeys(chosen))

    return parse


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stalenum",
        description="Flag numbers in notebook prose that no longer match what the code prints.",
    )
    parser.add_argument("--version", action="version", version=f"stalenum {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    check = sub.add_parser(
        "check",
        help="re-run notebooks and compare the numbers in their prose with the outputs",
        description=(
            "Re-run each notebook in a fresh kernel, keep its stored outputs for comparison, "
            "and report prose numbers that matched a stored output whose value has changed. "
            "The notebook files are never modified."
        ),
    )
    check.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="notebooks, or folders of them (hidden folders and build, dist, env, venv, _build, "
        "node_modules, site-packages and __pycache__ inside a folder are skipped)",
    )
    run = check.add_argument_group("where the new outputs come from")
    run.add_argument(
        "--no-exec",
        action="store_true",
        help="do not run anything; compare the prose with the stored outputs only",
    )
    run.add_argument(
        "--against",
        metavar="REV|FILE",
        help=(
            "do not run anything; take the old outputs from this git revision (such as HEAD) "
            "or notebook file, and the new outputs from the notebook as it is now"
        ),
    )
    run.add_argument("--kernel", metavar="NAME", help="kernel to use, default: the notebook's own")
    run.add_argument(
        "--timeout",
        type=float,
        default=600,
        metavar="SEC",
        help="seconds a cell may run before it is interrupted, rounded up to whole seconds, "
        "at most 30 days (default 600, 0 for no limit)",
    )
    run.add_argument("--cwd", metavar="DIR", help="working directory, default: the notebook's")

    rule = check.add_argument_group("what counts")
    rule.add_argument(
        "--window",
        type=int,
        default=None,
        metavar="N",
        help=(
            "code cells searched before and after each markdown cell, 0 for all "
            "(default: 2 for two-digit numbers, 3 for three digits, all for four or more)"
        ),
    )
    rule.add_argument(
        "--min-digits",
        type=int,
        default=Options.min_digits,
        metavar="N",
        help="significant digits a prose number needs to be checked (default 2)",
    )
    rule.add_argument(
        "--rtol",
        type=float,
        default=Options.rtol,
        help="relative change in an output number that does not count as drift, a finite "
        "number, 0 or more (default 1e-6)",
    )
    rule.add_argument(
        "--atol",
        type=float,
        default=Options.atol,
        help="absolute change in an output number that does not count as drift, a finite "
        "number, 0 or more (default 1e-12)",
    )
    rule.add_argument(
        "--near",
        action="store_true",
        help="also list prose numbers within 5%% of the only numbers printed next to them",
    )

    out = check.add_argument_group("output")
    out.add_argument(
        "--show",
        type=_kinds(ALL_KINDS, everything=True),
        default=(),
        metavar="KINDS",
        help=(
            "more kinds to list, comma separated: untraceable, verified, matched, ambiguous, "
            "unchecked, or all"
        ),
    )
    out.add_argument("--json", metavar="FILE", help="write the full report as JSON (- for stdout)")
    out.add_argument(
        "--fail-on",
        type=_kinds(_FAIL_KINDS),
        default=("stale", "error"),
        metavar="KINDS",
        help=(
            "what makes the exit code 1, comma separated: stale, stale-output, near, ambiguous, "
            "untraceable, drift, error (default: stale,error)"
        ),
    )
    out.add_argument(
        "-q", "--quiet", action="store_true", help="print only notebooks with something to report"
    )
    out.add_argument("--no-color", action="store_true", help="never colour the output")
    return parser


def _collect(paths: list[str]) -> tuple[list[Path], list[str], dict[str, int]]:
    """The notebooks to check, the paths that do not exist, and what a folder scan left out."""
    found: list[Path] = []
    missing: list[str] = []
    skipped: dict[str, int] = {}  # folder name -> notebooks under it
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for nb in sorted(path.rglob("*.ipynb")):
                parts = nb.relative_to(path).parts[:-1]
                left_out = [part for part in parts if part.startswith(".") or part in _SKIP_DIRS]
                if left_out:
                    skipped[left_out[0]] = skipped.get(left_out[0], 0) + 1
                else:
                    found.append(nb)
        elif path.exists():
            found.append(path)
        else:
            missing.append(raw)
    return found, missing, skipped


def _failed(result: Result, fail_on: tuple[str, ...]) -> bool:
    for kind in fail_on:
        if kind == "drift":
            if result.drift:
                return True
        elif kind == "error":
            if result.errors:
                return True
        elif result.counts.get(kind, 0):
            return True
    return False


def _interesting(result: Result, show: tuple[str, ...]) -> bool:
    if result.failure or result.drift or result.errors:
        return True
    return any(finding.kind in show for finding in result.findings)


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code: 0, 1, 2, or 130 after Ctrl-C."""
    for stream in (sys.stdout, sys.stderr):
        # A terminal or pipe that cannot show a character gets an escape, never an error.
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.reconfigure(errors="backslashreplace")
    try:
        return _run(argv)
    except KeyboardInterrupt:
        print("stalenum: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # exit code 1 is reserved for findings
        print(
            f"stalenum: internal error, please report it: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2


def _run(argv: list[str] | None) -> int:
    args = _parser().parse_args(argv)
    notebooks, missing, skipped = _collect(args.paths)
    for raw in missing:
        print(f"stalenum: no such file or folder: {raw}", file=sys.stderr)
    if missing:
        return 2
    if skipped:
        count = sum(skipped.values())
        noun = "notebook" if count == 1 else "notebooks"
        names = ", ".join(sorted(skipped))
        print(
            f"stalenum: skipped {count} {noun} in folders named {names}; "
            "name a notebook or such a folder to check it",
            file=sys.stderr,
        )
    if not notebooks:
        print("stalenum: no notebooks found", file=sys.stderr)
        return 2
    wrong = _check_numbers(args)
    if wrong:
        print(f"stalenum: {wrong}", file=sys.stderr)
        return 2
    if args.json and args.json != "-":
        target = Path(args.json)
        inputs = [*notebooks, *([Path(args.against)] if args.against else [])]
        if target.suffix == ".ipynb" or any(
            target.exists() and source.is_file() and target.samefile(source) for source in inputs
        ):
            print(
                f"stalenum: --json {args.json} would overwrite a file that is being read; "
                "give the report another name",
                file=sys.stderr,
            )
            return 2

    options = Options(
        window=args.window,
        min_digits=args.min_digits,
        rtol=args.rtol,
        atol=args.atol,
        near=args.near,
    )
    json_to_stdout = args.json == "-"
    progress = sys.stderr.isatty() and not json_to_stdout and len(notebooks) > 1
    results: list[Result] = []
    for n, path in enumerate(notebooks, 1):
        if progress:
            print(f"[{n}/{len(notebooks)}] {path}", file=sys.stderr)
        try:
            result = check_notebook(
                path,
                execute=not args.no_exec,
                against=args.against,
                options=options,
                kernel=args.kernel,
                timeout=args.timeout,
                cwd=args.cwd,
            )
        except Exception as exc:  # a bug here must not look like a finding
            mode = "baseline" if args.against else ("stored" if args.no_exec else "exec")
            result = Result(path=str(path), mode=mode)
            result.failure = f"internal error, please report it: {type(exc).__name__}: {exc}"
        results.append(result)

    show = tuple(dict.fromkeys((*DEFAULT_KINDS, *args.show)))
    unwritten = False
    if args.json:
        report = to_json(results, options)
        document = json.dumps(report, indent=2, ensure_ascii=False)
        if json_to_stdout:
            encoding = (getattr(sys.stdout, "encoding", None) or "").lower().replace("-", "")
            if encoding != "utf8":
                # Escapes written by the stream would not be JSON. These are.
                document = json.dumps(report, indent=2, ensure_ascii=True)
            print(document)
        else:
            try:
                Path(args.json).write_text(document + "\n", encoding="utf-8")
            except OSError as exc:
                print(f"stalenum: could not write {args.json}: {exc}", file=sys.stderr)
                unwritten = True
    if not json_to_stdout:
        listed = [r for r in results if _interesting(r, show)] if args.quiet else results
        color = sys.stdout.isatty() and not args.no_color and "NO_COLOR" not in os.environ
        width = shutil.get_terminal_size((120, 24)).columns if sys.stdout.isatty() else 120
        if listed:
            sys.stdout.write(render_text(listed, show=show, color=color, width=width))
        elif not args.quiet:
            print("nothing to report")

    if unwritten or any(result.failure for result in results):
        return 2
    return 1 if any(_failed(result, args.fail_on) for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
