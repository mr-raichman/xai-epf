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
from xai_epf.door import Door
from xai_epf.passes.protocol.progress import Progress

if TYPE_CHECKING:
    from multiprocessing.connection import Connection, PipeConnection

# An end of the pipe between the parent and a process: on Windows, a class of its own.
type _End = Connection | PipeConnection


class Label(NamedTuple):
    """What tells a task from every other.

    The kind is `trial` or `fit`, and the number the trial's or the rank of the fit's
    configuration.
    """

    family: str
    seed: int
    kind: str
    number: int

    def __str__(self) -> str:
        return f"{self.family} seed {self.seed} {self.kind} {self.number}"


# A task and what it is called with. A new process imports the function by its name, so
# it stands at the top of a module.
type Task[Result] = tuple[Label, Callable[..., Result], tuple[object, ...]]


def done[Result](
    door: Door,
    tasks: Iterable[Task[Result] | None],
    log: Path,
    progress: Progress,
    on_return: Callable[[Label, Result], None],
    on_failure: Callable[[Label], None],
) -> list[BaseException]:
    """Do the tasks, `WORKERS` at once, and return the bugs among those that failed.

    A task is read from `tasks` only as a process is free for it, so that what is ready
    depends on what returned. `None` means that none is ready yet, and another is read
    when one of those running ends; with none running, it is the end. One that fails
    stops no other. An exception of `on_return` or of `on_failure`, or a Ctrl+C, ends
    them all at once.
    """
    tasks = iter(tasks)
    bugs: list[BaseException] = []
    os.environ.update(_environment())
    processes = _Processes[Result](door, log)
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
                door.append(log, [told])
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
    """Return the variables that limit the threads of each process that starts now.

    A new interpreter reads them as it loads NumPy, LightGBM and TensorFlow. Between
    TensorFlow's operations, a single thread, the value with which the limit was
    measured.
    """
    from xai_epf.parameters import THREADS

    return {
        "OMP_NUM_THREADS": str(THREADS),
        "TF_NUM_INTRAOP_THREADS": str(THREADS),
        "TF_NUM_INTEROP_THREADS": "1",
    }


def _feed[Result](
    processes: "_Processes[Result]",
    tasks: Iterator[Task[Result] | None],
    progress: Progress,
) -> None:
    """Start tasks until `WORKERS` run or none is ready."""
    from xai_epf.parameters import WORKERS

    while processes.running() < WORKERS:
        task = next(tasks, None)
        if task is None:
            return
        processes.start(task)
        progress.start(task[0].family)


class _Failure(Exception):
    """The bug that failed a task, as text: the line of its error, and its traceback.

    As text it always reaches the parent, where an exception whose class takes other
    arguments than its message cannot be made again.
    """

    def __init__(self, line: str, trace: str) -> None:
        super().__init__(line, trace)
        self.trace = trace
        self._line = line

    def __str__(self) -> str:
        return self._line


class _Processes[Result]:
    """The tasks running, each in a new process, by the end of the pipe it answers on.

    New for each: for every training step it traces, TensorFlow registers a gradient
    that it never deletes and that keeps the network's variables.
    """

    def __init__(self, door: Door, log: Path) -> None:
        if TYPE_CHECKING:
            from multiprocessing.context import SpawnProcess

        self._door, self._log = door, log
        self._running: dict[_End, tuple[Label, SpawnProcess]] = {}

    def running(self) -> int:
        return len(self._running)

    def start(self, task: Task[Result]) -> None:
        from contextlib import suppress

        label, function, arguments = task
        ours, theirs = multiprocessing.Pipe()
        process = self._door.spawn(_do, (self._log, theirs))
        self._running[ours] = label, process
        # The process alone holds it from here on, so that its death closes it.
        theirs.close()
        # Once it has started, and not with it: what loading the function's module
        # writes goes to the log too. That it died before is told as it is waited for.
        with suppress(OSError):
            ours.send((function, arguments))

    def outcomes(self) -> Iterator[tuple[Label, Result | Refusal | _Failure]]:
        """Yield what came of each task as it ends, those started since too."""
        while self._running:
            yield from self._settled()

    def _settled(self) -> Iterator[tuple[Label, Result | Refusal | _Failure]]:
        """Wait for a task to end, and yield what came of each that did.

        A process that died, as one the system kills, is no bug of its task.
        """
        ready = wait(list(self._running))
        # What a task wrote is there from now on.
        self._door.end_moment()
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
    """End every process at once, its task lost."""
    for process in multiprocessing.active_children():
        process.terminate()
        process.join()


def _do(log: Path, theirs: _End) -> None:
    """Do the task `theirs` hands, in this process, and answer what came of it."""
    import signal
    import threading

    # A Ctrl+C reaches every process, and the parent is who stops this one: its task
    # would fail, and be told so.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # A daemon, which never keeps the process alive.
    threading.Thread(target=_orphaned, daemon=True).start()
    # A door of its own, the pass's being in the parent.
    Door().append_output(log)
    try:
        _answer(theirs)
    except (Refusal, _Failure) as error:
        theirs.send(error)


def _orphaned() -> None:
    """End this process when its parent is gone: none would collect anything from it."""
    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("no process started this one to wait for")
    wait([parent.sentinel])
    os._exit(1)


def _answer(theirs: _End) -> None:
    """Answer what the task returns, or raise a refusal or a `_Failure`.

    The machine running out of memory or of disk is a refusal, whoever raises it.
    """
    import traceback

    from xai_epf import machine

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
