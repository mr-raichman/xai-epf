"""How a pool of processes runs a task: another could do it with the same project."""

import concurrent.futures
from collections.abc import Callable, Iterator, Mapping
from types import TracebackType
from typing import Self

from xai_epf.door import Door
from xai_epf.shared.task_label import TaskLabel


def make_pool[Argument, Result, Broken: Exception](
    door: Door,
    workers: int,
    started: Callable[[Argument], None],
    argument: Argument,
    environment: Mapping[str, str],
    broken: Callable[[str, str], Broken],
) -> "Pool[Result, Broken]":
    """Return a pool of `workers` processes, each starting with `started(argument)`.

    Each process inherits the variables of `environment`, `{name: value}`, set in this
    one before any starts. A process that dies breaks the pool: each task that cannot
    run or end for it is handed up as `broken(line, trace)`, `line` being the class and
    the message of the error and `trace` its traceback, both as text.
    """
    return Pool(door, workers, started, argument, environment, broken)


class Pool[Result, Broken: Exception]:
    """Up to `workers` processes, a new one for every task, from `with` to its end.

    `started` is called with `argument` at the start of each process. The function of a
    task must live in a module, as a new process imports it by its name. Each task has a
    label of its own, by which it is told.
    """

    def __init__[Argument](
        self,
        door: Door,
        workers: int,
        started: Callable[[Argument], None],
        argument: Argument,
        environment: Mapping[str, str],
        broken: Callable[[str, str], Broken],
    ) -> None:
        import os

        # Before any process starts: each, with `spawn`, is a new interpreter that reads
        # what its variables say as it loads NumPy, LightGBM and TensorFlow.
        os.environ.update(environment)
        self._opened = door.make_pool(workers, started, (argument,))
        self._broken = broken
        self._running: dict[concurrent.futures.Future[Result], TaskLabel] = {}

    def __enter__(self) -> Self:
        self._executor = self._opened.__enter__()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> bool | None:
        return self._opened.__exit__(kind, error, trace)

    def __len__(self) -> int:
        return len(self._running)

    def submit(
        self, label: TaskLabel, function: Callable[..., Result], *arguments: object
    ) -> Broken | None:
        """Give the pool a task, `function` called with `arguments`, named `label`.

        Return `None`, or what `make_pool`'s `broken` made where the pool no longer
        accepts one because a process of it died, which then took none.
        """
        try:
            future = self._executor.submit(function, *arguments)
        except concurrent.futures.BrokenExecutor as error:
            return self._told(error)
        self._running[future] = label
        return None

    def settled(
        self, seconds: float
    ) -> Iterator[tuple[TaskLabel, Result | BaseException]]:
        """Wait up to `seconds` for a task to end, and yield each of those that ended.

        Each is `(label, outcome)`: what the task returned, or the exception it raised,
        or what `make_pool`'s `broken` made where a process of the pool died. A task
        that ended is no longer counted as running once it is yielded.
        """
        ready, _ = concurrent.futures.wait(
            self._running,
            timeout=seconds,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        for future in ready:
            label = self._running.pop(future)
            error = future.exception()
            if error is None:
                yield label, future.result()
            elif isinstance(error, concurrent.futures.BrokenExecutor):
                yield label, self._told(error)
            else:
                yield label, error

    def _told(self, error: concurrent.futures.BrokenExecutor) -> Broken:
        """Return what `broken` makes of the error of a pool that broke."""
        from xai_epf.outside import traceback

        return self._broken(f"{type(error).__name__}: {error}", traceback.told(error))
