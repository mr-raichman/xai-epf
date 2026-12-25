"""The processes that do the tasks of a pass, several at once.

Only the parent writes to the terminal, where the block could not be written again if a
line of a process fell into it.
"""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from xai_epf import Refusal
from xai_epf.door import Door
from xai_epf.outside import multiprocessing, traceback
from xai_epf.outside.concurrent import Pool
from xai_epf.run.block import Block
from xai_epf.shared.task_label import TaskLabel

# Seconds the parent waits for some task to return before looking again. Where a wait
# cannot be interrupted, as the acquiring of a lock outside POSIX according to the
# documentation of `threading`, it is what a Ctrl+C can take to reach it.
_WAIT = 1

# A task as the pool takes it: what it is told by, the function and what it is called
# with.
type Task[Result] = tuple[TaskLabel, Callable[..., Result], tuple[object, ...]]


class _Failure(Exception):
    """The failure of a task that is not a refusal, with the traceback of its process.

    `line` is the error's class and message.
    """

    def __init__(self, line: str, trace: str) -> None:
        super().__init__(line, trace)
        self.line, self.trace = line, trace

    def __str__(self) -> str:
        return self.line


class _Undone(_Failure):
    """That of a task that a dead process left undone, as one the system kills.

    It is no bug of the task.
    """


def _environment(threads: int) -> dict[str, str]:
    """Return the environment variables limiting each process's threads to `threads`.

    Between TensorFlow operations, a single thread, the value with which the limit was
    measured.
    """
    return {
        "OMP_NUM_THREADS": str(threads),
        "TF_NUM_INTRAOP_THREADS": str(threads),
        "TF_NUM_INTEROP_THREADS": "1",
    }


def _started(log: Path) -> None:
    """Prepare a process of the pool, with its output to `log`.

    The process takes no notice of a Ctrl+C, since the parent stops it, and ends when
    the parent is no longer there.
    """
    from xai_epf.outside import signal, threading

    # With the Ctrl+C, which reaches all the processes, the task would fail and the
    # process would go on to the next one.
    signal.ignore_interrupt()
    threading.background(_orphaned)
    # The process has a door of its own, that of the pass being in the parent.
    Door().append_output(log)


def _orphaned() -> None:
    """End this process when its parent is gone: none would collect anything from it."""
    from xai_epf.outside import os

    multiprocessing.wait_for_parent()
    os.exit_now(1)


def _task[Result](function: Callable[..., Result], *arguments: object) -> Result:
    """Run a task; a failure that is not a refusal comes out of it as a `_Failure`.

    As text it always reaches the parent: an exception that cannot be made again there,
    as one whose class takes other arguments than its message, breaks the pool. The
    machine running out of memory or of disk is a refusal, whoever raises it.
    """
    from xai_epf.outside import errno

    try:
        return function(*arguments)
    except Refusal:
        raise
    except Exception as error:
        spent = errno.exhausted(error)
        if spent is not None:
            raise Refusal(spent) from error
        trace = traceback.told(error)
        raise _Failure(f"{type(error).__name__}: {error}", trace) from error


def _logged(
    door: Door, log: Path, label: TaskLabel, message: str, trace: str | None
) -> None:
    """Add to `log` the failure of a task, `label`.

    A refusal, without `trace`, by its message, which the block cuts at the terminal's
    width; any other failure, by its traceback.
    """
    family, seed, kind, number = label
    failed = f"{family} seed {seed} {kind} {number} failed:"
    if trace is None:
        door.append(log, [f"{failed} {message}"])
    else:
        door.append(log, [failed, trace.removesuffix("\n")])


def _fed[Result](
    door: Door,
    pool: Pool[Result, _Undone],
    tasks: Iterator[Task[Result] | None],
    workers: int,
    block: Block,
    log: Path,
    on_failure: Callable[[TaskLabel], None] | None,
) -> bool:
    """Give the pool tasks from `tasks` until `workers` of them are running.

    It stops before if `tasks` runs out or gives `None`. It counts each task in `block`
    as begun. A task the pool no longer accepts, because a process of its own has died,
    fails without having taken any process: it is saved to `log`, calls
    `on_failure(label)` and stops its seed in `block`. It then returns true, and the
    pool is to receive no more.
    """
    while len(pool) < workers:
        task = next(tasks, None)
        if task is None:
            return False
        label, function, arguments = task
        error = pool.submit(label, _task, function, *arguments)
        if error is not None:
            _logged(door, log, label, error.line, error.trace)
            if on_failure is not None:
                on_failure(label)
            block.stop(label[0], label[1], error.line)
            return True
        block.start(label[0])
    return False


def _settled[Result](
    pool: Pool[Result, _Undone],
) -> Iterator[tuple[TaskLabel, Result | BaseException]]:
    """Yield each task that returns, as `settled` of `pool`, until none is running."""
    while len(pool):
        yield from pool.settled(_WAIT)


def done[Result](
    door: Door,
    tasks: Iterable[Task[Result] | None],
    workers: int,
    threads: int,
    log: Path,
    block: Block,
    on_return: Callable[[TaskLabel, Result], None] | None = None,
    on_failure: Callable[[TaskLabel], None] | None = None,
    on_bug: Callable[[BaseException], None] | None = None,
) -> dict[TaskLabel, Result]:
    """Run the tasks in `workers` processes of `threads` threads each.

    Each task is `((family, seed, kind, number), function, arguments)`: the kind,
    `trial` or `fit`, and the number of the trial or the rank of the configuration. The
    function must live in a module, because a new process imports it by its name. From
    `tasks` they are read until `workers` are running, at the start and each time one
    returns, and there are never more at once. A task `None` means that none is ready
    yet, and another is read when another one returns; if none is running, it ends. It
    returns the result of each label that returned. A task that fails does not stop the
    others, and a Ctrl+C ends them all at once, as an exception of `on_return`, of
    `on_failure` or of `on_bug` does. Each task is counted in `block` when it begins;
    each one returned calls `on_return(label, result)` and is counted there, and each
    one failed calls `on_failure(label)` and counts its seed there as failed; the block
    is closed on ending. One failed by a bug, neither a refusal nor a dead process,
    calls `on_bug(error)` too, the error to be raised, with a note of the task it is of.
    A dead process, as one the system kills, breaks the pool: the running tasks fail,
    the one the pool no longer accepts too, and no more are read. The output of
    the processes is added to `log`, and each failure too, a refusal by its message and
    any other by its traceback. It leaves the threads' limit in the environment of this
    process. Each task has a new process.
    """
    from xai_epf.outside import concurrent

    tasks = iter(tasks)
    results: dict[TaskLabel, Result] = {}
    broken = False
    with concurrent.make_pool(
        door, workers, _started, log, _environment(threads), _Undone
    ) as pool:
        try:
            broken = _fed(door, pool, tasks, workers, block, log, on_failure)
            for label, outcome in _settled(pool):
                family, seed, kind, number = label
                trace = None
                if not isinstance(outcome, BaseException):
                    results[label] = outcome
                    if on_return is not None:
                        on_return(label, outcome)
                    block.advance(family, seed, kind)
                    broken = broken or _fed(
                        door, pool, tasks, workers, block, log, on_failure
                    )
                    continue
                if isinstance(outcome, Refusal):
                    message = str(outcome)
                elif isinstance(outcome, _Failure):
                    message, trace = outcome.line, outcome.trace
                else:
                    # The pool itself, not the task, as a result that cannot be sent.
                    message = f"{type(outcome).__name__}: {outcome}"
                    trace = traceback.told(outcome)
                _logged(door, log, label, message, trace)
                if on_failure is not None:
                    on_failure(label)
                if on_bug is not None and not isinstance(outcome, (Refusal, _Undone)):
                    outcome.add_note(f"{family} seed {seed} {kind} {number} failed")
                    on_bug(outcome)
                block.fail(family, seed, message)
                # After counting the failure, so that the seed gives no more.
                broken = broken or _fed(
                    door, pool, tasks, workers, block, log, on_failure
                )
        except BaseException:
            # Without it, leaving the `with` would wait for each process to finish its
            # task.
            multiprocessing.terminate_children()
            block.close()
            raise
    block.close()
    return results
