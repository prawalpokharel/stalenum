# stalenum

Notebooks quote their own results. A sentence says "the mean is 32.9 minutes" because a
cell printed `32.922` when the sentence was written. Later the data or the code changes,
the cell prints something else, and the sentence still says 32.9.

`stalenum` re-runs a notebook in a fresh kernel and reports the numbers typed in the
prose that no longer match what the code prints. It also lists the outputs that changed.

**`stalenum check` executes the notebook's code.** That code can do anything a program
can do on your machine, such as writing files or using the network. Run `check` only on
notebooks you trust, or in a sandbox. `--no-exec` and `--against` execute nothing.

## Install

```bash
pip install "stalenum[exec]"
```

The `exec` extra adds `nbclient`, `jupyter_client` and `ipykernel`. Without it the
package has no dependencies, and `--no-exec` and `--against` still work. Python 3.10 or
newer is needed.

## Demo

`examples/deliveries.ipynb` was run when its data file had 120 rows, and its prose
quotes the numbers from that run. The file now has 150 rows.

```bash
stalenum check examples/deliveries.ipynb
```

```text
examples/deliveries.ipynb
  re-ran 4 code cells in 1.6 s (kernel python3)

  kind   cell:line  prose  from    stored          new     suggested  context
  -----  ---------  -----  ------  --------------  ------  ---------  ----------------------------------------
  STALE  3:1        120    cell 2  120             150     150        The file has 120 deliveries. The mean is 32....
  STALE  3:1        32.9   cell 2  32.922          32.477  32.5       ...veries. The mean is 32.9 minutes and the med...
  STALE  3:1        31.75  cell 2  31.75           29.95   29.95      ...2.9 minutes and the median is 31.75 minutes.
  STALE  5:1        16.7%  cell 4  0.1666666666..  0.16    16.0%      About 16.7% of the deliveries took longer th...
  STALE  9:1        28.67  cell 8  28.67           36.34   36.34      ...f 20 deliveries had a mean of 28.67 minutes.

  output  changed  largest  stored -> new
  ------  -------  -------  ----------------------------------------
  cell 2  3 of 3   20%      120 -> 150, 32.922 -> 32.477, 31.75 -> 29.95
  cell 4  1 of 1   4.0%     0.1666666666.. -> 0.16
  cell 8  1 of 2   21%      28.67 -> 36.34

  prose: 9 numbers checked: 5 stale, 3 verified, 1 not traceable
  outputs: 3 of 4 code cells changed

STALE: the prose matched the stored output, and the new output says something else
```

The exit code is 1. Cell 8 draws a random sample without a seed, so its new value is
different on every run. `--show all` also lists the four numbers that were left alone.

## How a number is judged

A prose number is only flagged when it is **anchored**: it agreed with a number in the
stored output of a nearby code cell. Each stored output number is paired with the number
that replaced it in the fresh output. If the prose agreed with the stored number and
does not agree with its replacement, the prose number is `stale`.

| kind | meaning | fails the run |
| --- | --- | --- |
| `stale` | matched the stored output, and the new output says something else | yes |
| `stale-output` | matches the new output, and the stored output says something else | no |
| `near` | close to the only number printed next to it (needs `--near`) | no |
| `ambiguous` | the matched output changed, and the prose may still be right | no |
| `unchecked` | the matched cell raised an error, or printed no numbers or too few digits | no |
| `verified` | agrees with the stored output and with the new one | no |
| `matched` | agrees with a stored output (only with `--no-exec`) | no |
| `untraceable` | agrees with no nearby output | no |

The first three kinds are listed. `--show` lists more and `--fail-on` chooses which
kinds fail the run.

A number is `ambiguous` when the same value is still printed elsewhere, in that output
or a nearby one, when the fresh output prints it in a different place, or when the code
states it as an input. A simulation started from `p = 0.25` prints `0.2533`, and "with
chance 25%" is about the input. The input rule applies when the output matched only by
rounding and the value is typed in the matched cell or in a code cell shortly before it.

The comparison follows the digits that were typed. Prose `32.9` agrees with output
`32.922`, `14.5%` with `0.14516`, `9,974` with `9974`, `3.25 × 10^-5` with `3.2468e-05`
and "a drop of 37.69" with `-37.691`. The same value with more digits is not a change.

A fresh number with fewer digits is read as having lost trailing zeros, so `0.5` after
`0.45` is `0.50`. This needs both numbers in the same notation with the leading digit
in the same place, so not a switch to scientific notation or a step across a power of
ten. It also needs stored outputs from one fresh run from the top: the cells that ran
have the execution counts 1, 2, 3 and so on, as "Restart and Run All", nbclient and
papermill leave them. A cell with outputs and no count, as `nbstripout --keep-output`
leaves it, is not from a known run. With `--against` that holds for both versions, and
the code must be the same: the same code cells in the same order, with the same text
apart from blank lines and spaces at line ends. Otherwise the number is `unchecked`
while the prose still rounds to it.

Short numbers match by accident, so one-digit numbers are not checked, and two-digit
and three-digit numbers are only looked for two or three code cells away, in small
outputs. Longer numbers are looked for in the whole notebook. `--min-digits` and
`--window` change this. Code, URLs, citations, list numbering, references such as
"Figure 3", dates, times and version strings are not read as prose numbers.

## Where the new outputs come from

- `stalenum check nb.ipynb` re-runs the notebook in its own folder. The file is never
  written to. A cell that runs past `--timeout` seconds (default 600, rounded up to
  whole seconds, 0 for no limit, at most 30 days) is interrupted and listed as a
  `TimeoutError`. If it ignores the interrupt, its kernel and the processes the cell
  started are killed, and the notebook is reported as not checked.
  A process that the cell started in a session of its own keeps running.
- `stalenum check --no-exec nb.ipynb` only says which prose numbers match a stored
  output. It never reports a stale number.
- `stalenum check --against HEAD nb.ipynb` takes the old outputs from a git revision or
  from another notebook file, and the new outputs from the file as it is now. This
  catches a notebook that was re-run and saved without updating its prose.

Given a folder, `check` reads every `.ipynb` file under it, except in hidden folders
and in build and environment folders (`stalenum check --help` names them). It prints
how many it skipped.

The second table lists code cells whose numbers changed by more than `--rtol` or
`--atol` (defaults 1e-6 and 1e-12; each a finite number, 0 or more). Lines that did not change are found first and hold the others in place, so a
new row does not shift every number after it. A cell that raises a new error is listed
and fails the run. `--json FILE` writes every prose number that was checked.

## Exit codes

| code | meaning |
| --- | --- |
| 0 | nothing in `--fail-on` was found |
| 1 | something in `--fail-on` was found (default: `stale,error`) |
| 2 | a notebook could not be read or run, or the command line was wrong |
| 130 | interrupted with Ctrl-C, or stopped with SIGTERM while a notebook runs |

## pre-commit

```yaml
repos:
  - repo: https://github.com/prawalpokharel/stalenum
    rev: v0.1.1
    hooks:
      - id: stalenum
```

The `stalenum` hook runs `stalenum check --against HEAD` on the staged notebooks and
executes nothing. It fails when an output changed and the prose that quoted it was left
behind. A new notebook passes, and so does every notebook in a repository without
commits. The hook also fails when a stored output is an error that the version at
`HEAD` did not have. `args: [--fail-on, stale]` allows that.

The second hook, `stalenum-exec`, re-runs the staged notebooks with the `stalenum` and
the kernel of the environment that pre-commit is started from.

## Switching the check off

- The cell tag `stalenum-ignore` leaves a markdown cell unchecked, and a code cell
  unused as a source.
- `<!-- stalenum: ignore -->` skips its line, or the next line when it stands alone.
- `<!-- stalenum: off -->` and `<!-- stalenum: on -->`, each on a line of its own, skip
  the lines between them. `<!-- stalenum: ignore-cell -->` skips its markdown cell.

## Limits

- A number that was typed wrong from the start, or that the code never prints, has no
  anchor and is not flagged. Neither is any number once the stored outputs were cleared
  or re-generated. `--near` lists some of the first kind.
- A short prose number can match an unrelated output by accident, and an input typed in
  the code can excuse a stale number that happens to equal it.
- A re-run cannot tell whether the code was edited after the stored outputs were made.
  If it was edited to print fewer digits, a number that is still right is reported.
- Rows that are worded alike are held in place by rows that kept their values: three
  or more in a row, or one that each output prints only once. Where a row was added
  and no such row is near it, the rows after it are paired one place off.
- SIGTERM outside a kernel run, such as with `--against` or between two notebooks,
  ends stalenum with the shell's code 143 and no message.
- A code cell that never ran but sits above cells that did, with counts such as 1, none,
  2, still counts as one fresh run. The re-run executes that cell, so the fresh output
  can differ for that reason alone.
- papermill run with `-p` gives its injected-parameters cell a new id each time, so
  `--against` between two papermill outputs sees changed code, and a number with fewer
  digits is `unchecked`.
- An unseeded cell gives a different number on every run, so its prose is reported
  every time. Seed the cell or switch the check off for that sentence.
- Numbers written as words, numbers in images and fractions such as "1/3" are not read.
  A two-part version such as "numpy 1.26" is read as a number. Only `.ipynb` files are
  read.

## What has been verified

- `pytest` passes with 311 tests, including runs in a real kernel, on macOS 26.6
  (arm64) with Python 3.12, and with Python 3.10 at the lowest versions the `exec` extra
  allows (nbclient 0.8.0, jupyter_client 7.0.0, ipykernel 6.4.0) and traitlets 5.4.0.
  The 296 tests of version 0.1.0 also passed with Python 3.10, 3.11, 3.13, 3.14 and
  3.15, with jupyter_core 4.12.0 and nbformat 5.1.2, and in a Linux (aarch64) container
  with Python 3.12. `ruff check` is clean. Everything below was run on macOS with
  Python 3.12.
- In the seven notebooks of `tests/fixtures`, all 13 planted stale numbers are reported
  as stale, and none of the other 35 marked numbers is.
- `pip install .` in a new virtual environment gives a working `stalenum` command.
- With `pre-commit try-repo`, the `stalenum` hook failed on a stale number, passed once
  the sentence was corrected, and passed in a repository with no commits.
- A public notebook: `ipynb/Probability.ipynb` from <https://github.com/norvig/pytudes>
  (MIT license) at commit `ae9af1bf0cb5dcc1e1a86712d113dc1fe9f91be5`. It has 70 code
  cells and imports only the standard library.

  ```bash
  stalenum check Probability.ipynb --json report.json --no-color
  ```

  ```text
  Probability.ipynb
    re-ran 70 code cells in 10.0 s (kernel python3)

    output   changed   largest  stored -> new
    -------  --------  -------  ----------------------------------------
    cell 21  21 of 33  78%      9 -> 8, 6 -> 7, 6 -> 5; numbers 9 removed, 14 added
    cell 95  layout    -        numbers 8 removed, 8 added

    prose: 74 numbers checked: 10 verified, 64 not traceable
    outputs: 2 of 70 code cells changed
  ```

  The exit code is 0 and no prose number is reported. Cells 21 and 95 display items of
  a Python set of strings, and the order of such a set differs from one Python process
  to the next, so the numbers in those two rows differ on every run.

Not verified: Windows, kernels other than `python3`, the hooks inside a real
`git commit`, a CI service, and notebooks with more than 70 code cells.

## License

MIT
