"""How the tasks of a pass run, each in a process of its own, several at once.

Only the parent speaks to the terminal: a line of another process would fall into what
is written again in its place there. What the others write goes to a log.
"""

import multiprocessing
import os
from collections.abc import Callable, Iterable, Iterator
from multiprocessing.connection import wait
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from xai_epf import Refusal
from xai_epf.runner.progress import Progress
from xai_epf.system import System

if TYPE_CHECKING:
    from multiprocessing.connection import Connection, PipeConnection

# An end of the pipe between the parent and a process: on Windows, a class of its own.
type _End = Connection | PipeConnection


class Label(NamedTuple):
    """`number` is the trial's, or the rank of the fit's configuration."""

    family: str
    seed: int
    kind: str
    number: int

    def __str__(self) -> str:
        return f"{self.family} seed {self.seed} {self.kind} {self.number}"


# A new process imports by its name the function, and the parent the class of what it
# returns: each stands at the top of a module.
type Task[Result] = tuple[Label, Callable[..., Result], tuple[object, ...]]


def done[Result](
    system: System,
    tasks: Iterable[Task[Result] | None],
    log: Path,
    progress: Progress,
    on_return: Callable[[Label, Result], None],
    on_failure: Callable[[Label], None],
) -> list[BaseException]:
    """Read a task only as a process is free: what is ready depends on what returned.

    `None` means that none is ready yet: another is read when one of those running ends,
    and with none running it is the end.
    """
    tasks = iter(tasks)
    bugs: list[BaseException] = []
    os.environ.update(_environment())
    processes = _Processes[Result](system, log)
    try:
        _feed(processes, tasks, progress)
        for label, outcome in processes.outcomes():
            family, seed, kind, _ = label
            if isinstance(outcome, (Refusal, _Failure)):
                told = f"{label} failed: {outcome}"
                if isinstance(outcome, _Failure):
                    told = f"{label} failed:\n{outcome.trace}"
                    outcome.add_note(told)
                    bugs.append(outcome)
                system.append(log, [told])
                on_failure(label)
                progress.fail(family, seed, str(outcome))
            else:
                on_return(label, outcome)
                progress.advance(family, seed, kind)
            # Once a failure is counted, so that its seed gives no more.
            _feed(processes, tasks, progress)
    except BaseException:
        _terminate()
        raise
    finally:
        progress.close()
    return bugs


def _environment() -> dict[str, str]:
    """Return what a new process reads as it loads NumPy, LightGBM and TensorFlow."""
    from xai_epf.parameters import THREADS

    return {
        "OMP_NUM_THREADS": str(THREADS),
        "TF_NUM_INTRAOP_THREADS": str(THREADS),
        # The value with which the limit was measured.
        "TF_NUM_INTEROP_THREADS": "1",
    }


def _feed[Result](
    processes: "_Processes[Result]",
    tasks: Iterator[Task[Result] | None],
    progress: Progress,
) -> None:
    from xai_epf.parameters import WORKERS

    while processes.running() < WORKERS:
        task = next(tasks, None)
        if task is None:
            return
        processes.start(task)
        progress.start(task[0].family)


class _Failure(Exception):
    """The bug as text, which always reaches the parent.

    An exception whose class takes other arguments than its message cannot be made again
    there.
    """

    def __init__(self, line: str, trace: str) -> None:
        # Both, as the parent makes it again by calling the class with them.
        super().__init__(line, trace)
        self.trace = trace
        self._line = line

    def __str__(self) -> str:
        return self._line


class _Processes[Result]:
    """Each task has a new process, for the memory TensorFlow never gives back.

    For every training step it traces, it registers a gradient that it never deletes and
    that keeps the network's variables.
    """

    def __init__(self, system: System, log: Path) -> None:
        if TYPE_CHECKING:
            from multiprocessing.context import SpawnProcess

        self._system, self._log = system, log
        self._running: dict[_End, tuple[Label, SpawnProcess]] = {}

    def running(self) -> int:
        return len(self._running)

    def start(self, task: Task[Result]) -> None:
        from contextlib import suppress

        label, function, arguments = task
        ours, theirs = multiprocessing.Pipe()
        process = self._system.spawn(_do, (self._log, theirs))
        self._running[ours] = label, process
        # The process alone holds it from here on, so that its death closes it.
        theirs.close()
        # Once it has started, and not with it: what loading the function's module
        # writes goes to the log too. That it died before is told as it is waited for.
        with suppress(OSError):
            ours.send((function, arguments))

    def outcomes(self) -> Iterator[tuple[Label, Result | Refusal | _Failure]]:
        """Wait too for those started while it yields."""
        while self._running:
            yield from self._settled()

    def _settled(self) -> Iterator[tuple[Label, Result | Refusal | _Failure]]:
        """Tell a process that died, as one the system kills, as no bug of its task."""
        ready = wait(list(self._running))
        # What a task wrote is there from now on.
        self._system.end_moment()
        for ours in [one for one in self._running if one in ready]:
            label, process = self._running.pop(ours)
            with ours:
                try:
                    outcome = ours.recv()
                    process.join()
                except (EOFError, OSError):
                    process.join()
                    outcome = Refusal(
                        f"its process died, with status {process.exitcode}"
                    )
            yield label, outcome


def _terminate() -> None:
    for process in multiprocessing.active_children():
        process.terminate()
        process.join()


def _do(log: Path, theirs: _End) -> None:
    import signal
    import threading

    # A Ctrl+C reaches every process, and the parent is who stops this one: its task
    # would fail, and be told so.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_orphaned, daemon=True).start()
    # One of its own, the pass's being in the parent.
    System().append_output(log)
    try:
        _answer(theirs)
    except (Refusal, _Failure) as error:
        theirs.send(error)


def _orphaned() -> None:
    """End with the parent: nothing else would collect what this process gives."""
    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("no process started this one to wait for")
    wait([parent.sentinel])
    os._exit(1)


def _answer(theirs: _End) -> None:
    """Refuse where the machine runs out of memory or of disk, whoever raises it."""
    import traceback

    from xai_epf.utils import machine

    try:
        function, arguments = theirs.recv()
        theirs.send(function(*arguments))
    except Refusal:
        raise
    except BaseException as error:
        spent = machine.exhausted(error)
        if spent is not None:
            raise Refusal(spent) from error
        raise _Failure(
            f"{type(error).__name__}: {error}",
            "".join(traceback.format_exception(error)).removesuffix("\n"),
        ) from error
