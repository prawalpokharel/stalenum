"""Running a notebook in a fresh kernel with nbclient."""

from __future__ import annotations

import contextlib
import copy
import math
import os
import signal
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .notebook import Notebook, from_dict

__all__ = ["ExecutionFailed", "ExecutionUnavailable", "Run", "execute"]

INSTALL_HINT = (
    "Re-running notebooks needs nbclient and a Jupyter kernel. Install them with\n"
    "    pip install 'stalenum[exec]'\n"
    "or pass --no-exec to compare the prose with the stored outputs only."
)


class ExecutionUnavailable(RuntimeError):
    """nbclient or the kernel the notebook asks for is not installed."""


class ExecutionFailed(RuntimeError):
    """The kernel could not be started or died before the notebook finished."""


# How long a cell that has passed its time limit gets to react to the interrupt
# before its kernel is stopped: this many seconds, or a tenth of the limit if that is more.
_GRACE = 15.0


def _kernel_pid(client: object) -> int | None:
    manager = getattr(client, "km", None)
    for holder in (getattr(manager, "provisioner", None), getattr(manager, "kernel", None)):
        pid = getattr(holder, "pid", None)
        if isinstance(pid, int):
            return pid
    return None


def _stop_kernel(pid: int) -> None:
    """Kill the kernel, and with it the processes its cells started.

    Jupyter starts a kernel as the leader of its own process group, so the
    group is killed when that is the case. Otherwise only the kernel is.
    """
    kill = getattr(signal, "SIGKILL", signal.SIGTERM)
    with contextlib.suppress(OSError, AttributeError):
        if os.getpgid(pid) == pid and pid != os.getpgrp():
            os.killpg(pid, kill)
            return
    with contextlib.suppress(OSError):
        os.kill(pid, kill)


# How long nbclient's own shutdown of the kernel may take after Ctrl-C. It asks the
# kernel to stop and kills it after a few seconds, so this is rarely reached.
_CLEANUP_WAIT = 30.0


def _cleanup_once(client: object) -> None:
    """Make nbclient shut the kernel down once, however often it is asked to.

    Each SIGINT and the end of the run each start nbclient's cleanup. Two of
    them at once race, and the loser fails on a kernel manager the winner has
    already dropped. Every request now waits on the first cleanup instead. All
    the tasks are kept on the client, so that ``_interrupted`` can see them end.
    """
    import asyncio

    original = client._async_cleanup_kernel  # type: ignore[attr-defined]
    shared: list[asyncio.Future] = []
    tasks: list[asyncio.Future] = []

    async def cleanup_kernel() -> None:
        caller = asyncio.current_task()
        if caller is not None:
            tasks.append(caller)
        if not shared:
            shared.append(asyncio.ensure_future(original()))
            tasks.append(shared[0])
        # shield: a cancelled caller must not cancel the cleanup the others wait on
        await asyncio.shield(shared[0])

    client._async_cleanup_kernel = cleanup_kernel  # type: ignore[attr-defined]
    client._stalenum_cleanups = tasks  # type: ignore[attr-defined]


def _interrupted(client: object) -> bool:
    """True when nbclient saw SIGINT or SIGTERM and began to shut the kernel down.

    nbclient shuts the kernel down in a task of its own. That task is run to its
    end here: a task dropped half way is closed by Python later, and its cleanup
    code then fails and prints a traceback.
    """
    import asyncio

    cleanup = getattr(client, "_async_cleanup_kernel_future", None)
    if cleanup is None:
        return False
    # The cleanup each SIGINT started, and the one they share (see _cleanup_once).
    tasks = {cleanup, *getattr(client, "_stalenum_cleanups", ())}
    with contextlib.suppress(Exception):
        loop = cleanup.get_loop()
        # The tasks that were watching the kernel fail once it is gone. Nobody waits for
        # them any more, and asyncio would print each one as an error on the way out.
        loop.set_exception_handler(lambda loop, context: None)
        pending = {task for task in tasks if not task.done()}
        if pending and not loop.is_running() and not loop.is_closed():
            loop.run_until_complete(asyncio.wait(pending, timeout=_CLEANUP_WAIT))
            pending = {task for task in pending if not task.done()}
            if pending:
                for task in pending:
                    task.cancel()
                loop.run_until_complete(asyncio.wait(pending, timeout=5))
    for task in tasks:
        with contextlib.suppress(Exception):
            if task.done() and not task.cancelled():
                task.exception()  # collect it, so that asyncio does not log it at exit
    return True


def _mark_timed_out(cell: dict, timeout: float | None) -> None:
    """Record in ``cell`` that it ran past the limit and was interrupted.

    The interrupt usually leaves a KeyboardInterrupt in the outputs, which is
    renamed. On a busy machine that output can arrive too late to be kept, and
    then the error is added, so that a cell cut short never looks like a cell
    that finished and printed less.
    """
    limit = f"{timeout:g} s" if timeout is not None else "the time limit"
    message = f"timed out after {limit} and was interrupted"
    outputs = cell.setdefault("outputs", [])
    outputs[:] = [
        output
        for output in outputs
        if not (output.get("output_type") == "error" and output.get("ename") == "KeyboardInterrupt")
    ]
    outputs.append(
        {
            "output_type": "error",
            "ename": "TimeoutError",
            "evalue": message,
            "traceback": [f"TimeoutError: {message}"],
        }
    )


@dataclass
class Run:
    notebook: Notebook
    kernel: str
    seconds: float
    notes: list[str] = field(default_factory=list)


def _pick_kernel(nb: Notebook, requested: str | None) -> tuple[str, list[str]]:
    from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel

    manager = KernelSpecManager()
    name = requested or nb.kernel_name or "python3"
    try:
        manager.get_kernel_spec(name)
        return name, []
    except NoSuchKernel:
        pass
    if requested is None and name != "python3" and nb.language in ("python", ""):
        try:
            manager.get_kernel_spec("python3")
        except NoSuchKernel:
            pass
        else:
            return "python3", [f"kernel {name!r} is not installed, used 'python3'"]
    raise ExecutionUnavailable(
        f"No Jupyter kernel named {name!r} is installed. "
        "Install one (for Python: pip install ipykernel), choose another with --kernel, "
        "or pass --no-exec."
    )


def whole_seconds(timeout: float | None) -> int | None:
    """``timeout`` as nbclient takes it: whole seconds, rounded up, or None for no limit.

    None and 0 mean no limit. A negative, infinite or NaN value is an error.
    """
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError(f"timeout must be a number of seconds or None, not {timeout!r}")
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError(f"timeout must be a finite number of seconds, 0 or more, not {timeout!r}")
    return math.ceil(timeout) or None


def execute(
    nb: Notebook,
    *,
    kernel: str | None = None,
    timeout: float | None = 600,
    cwd: str | Path | None = None,
) -> Run:
    """Run every code cell of ``nb`` in a new kernel and return the executed copy.

    The stored outputs of ``nb`` are left alone. Cells that raise do not stop
    the run, so one failure does not hide the cells after it. A cell that runs
    past ``timeout`` seconds is interrupted and recorded as a TimeoutError. If
    it does not react to the interrupt, the kernel is stopped and the run fails.
    ``timeout`` is rounded up to whole seconds, and None or 0 means no limit.
    """
    import asyncio

    timeout = whole_seconds(timeout)

    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError as exc:
        raise ExecutionUnavailable(INSTALL_HINT) from exc

    name, notes = _pick_kernel(nb, kernel)
    doc = copy.deepcopy(nb.raw)
    # Fill in what nbformat insists on, so that a sparse file runs like a complete one.
    if not isinstance(doc.get("metadata"), dict):
        doc["metadata"] = {}
    doc.setdefault("nbformat", 4)
    doc.setdefault("nbformat_minor", 5)
    for cell in doc["cells"]:
        if not isinstance(cell.get("metadata"), dict):
            cell["metadata"] = {}
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    node = nbformat.from_dict(doc)
    if cwd is None:
        cwd = nb.path.parent if nb.path is not None else Path.cwd()
    running: dict[str, float | int | None] = {"cell": None, "since": 0.0, "stopped": None}
    slow: set[int] = set()
    finished = threading.Event()

    def note_interrupts() -> None:
        """Record which cell is running whenever nbclient interrupts the kernel."""
        manager = getattr(client, "km", None)
        send = getattr(manager, "interrupt_kernel", None)
        if send is None or getattr(send, "stalenum_noted", False):
            return

        def interrupt(*args: object, **kwargs: object) -> object:
            if running["cell"] is not None:
                slow.add(int(running["cell"]))
            return send(*args, **kwargs)

        interrupt.stalenum_noted = True  # type: ignore[attr-defined]
        with contextlib.suppress(Exception):
            manager.interrupt_kernel = interrupt  # type: ignore[union-attr]

    def cell_started(cell: object, cell_index: int) -> None:
        note_interrupts()
        running["since"] = time.monotonic()
        running["cell"] = cell_index

    def cell_ended(cell: object, cell_index: int, execute_reply: object = None) -> None:
        # nbclient interrupts the kernel only when a cell passes the limit. Should the
        # interrupt not have been seen above, a late KeyboardInterrupt says the same.
        content = execute_reply.get("content", {}) if isinstance(execute_reply, dict) else {}
        late = timeout is not None and time.monotonic() - float(running["since"] or 0) >= timeout
        if late and content.get("ename") == "KeyboardInterrupt":
            slow.add(cell_index)
        running["cell"] = None

    def watch() -> None:
        assert timeout is not None
        limit = timeout + max(_GRACE, 0.1 * timeout)
        while not finished.wait(0.5):
            index = running["cell"]
            if index is None or time.monotonic() - float(running["since"] or 0) <= limit:
                continue
            pid = _kernel_pid(client)
            if pid is not None:
                running["stopped"] = index
                _stop_kernel(pid)
            return

    client = NotebookClient(
        node,
        timeout=timeout,
        kernel_name=name,
        allow_errors=True,
        interrupt_on_timeout=True,
        record_timing=False,
        resources={"metadata": {"path": str(cwd)}},
        on_cell_execute=cell_started,
        on_cell_executed=cell_ended,  # on_cell_complete fires when the request is sent
    )
    _cleanup_once(client)
    watchdog = threading.Thread(target=watch, daemon=True) if timeout is not None else None
    started = time.monotonic()
    # The kernel's own log goes to a scratch file, and is shown only if the run fails.
    with tempfile.TemporaryFile() as log:
        try:
            if watchdog is not None:
                watchdog.start()
            try:
                client.execute(stderr=log)
            finally:
                finished.set()
        except (Exception, asyncio.CancelledError) as exc:
            # A dead kernel, a start-up failure, a cell that would not stop, or Ctrl-C.
            # Ctrl-C while the kernel starts cancels the wait for it, with no other trace.
            if _interrupted(client) or isinstance(exc, asyncio.CancelledError):
                raise KeyboardInterrupt from None
            if running["stopped"] is not None:
                raise ExecutionFailed(
                    f"cell {int(running['stopped']) + 1} timed out after {timeout:g} s, did not "
                    "stop when interrupted, and its kernel was stopped"
                ) from exc
            message = f"{type(exc).__name__}: {exc}".strip().splitlines()[0]
            log.seek(0)
            tail = [
                line
                for line in log.read().decode("utf-8", "replace").splitlines()
                if line.strip() and "WARNING" not in line
            ][-3:]
            if tail:
                message += "\nkernel log: " + "\n".join(tail)
            raise ExecutionFailed(message) from exc
    if _interrupted(client):
        raise KeyboardInterrupt
    seconds = time.monotonic() - started
    for index in slow:
        _mark_timed_out(node.cells[index], timeout)
    return Run(notebook=from_dict(node, nb.path), kernel=name, seconds=seconds, notes=notes)
