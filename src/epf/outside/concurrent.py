"""How a pool of processes runs a task: another could do it with the same project."""

import concurrent.futures


def make_pool(workers, started, argument, environment, broken):
    """Return a pool of `workers` processes, each starting with `started(argument)`.

    Each process inherits the variables of `environment`, `{name: value}`, set in this
    one before any starts. A process that dies breaks the pool: each task that cannot
    run or end for it is handed up as `broken(line, trace)`, `line` being the class and
    the message of the error and `trace` its traceback, both as text.
    """
    return _Pool(workers, started, argument, environment, broken)


class _Pool:
    """Up to `workers` processes, a new one for every task, from `with` to its end.

    `started` is called with `argument` at the start of each process. The function of a
    task must live in a module, as a new process imports it by its name. Each task has a
    label of its own, by which it is told.
    """

    def __init__(self, workers, started, argument, environment, broken):
        import os

        # Before any process starts: each, with `spawn`, is a new interpreter that reads
        # what its variables say as it loads NumPy, LightGBM and TensorFlow.
        os.environ.update(environment)
        self._executor = concurrent.futures.ProcessPoolExecutor(
            workers,
            initializer=started,
            initargs=(argument,),
            # A new process for each task: for each training step it traces, TensorFlow
            # registers a gradient that it never deletes and that keeps the network's
            # variables. A pool with a limit of tasks per process starts them with
            # `spawn`, each a new interpreter.
            max_tasks_per_child=1,
        )
        self._broken = broken
        self._running = {}

    def __enter__(self):
        self._executor.__enter__()
        return self

    def __exit__(self, *exception):
        return self._executor.__exit__(*exception)

    def __len__(self):
        return len(self._running)

    def submit(self, label, function, *arguments):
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

    def settled(self, seconds):
        """Wait up to `seconds` for a task to end, and yield each of those that ended.

        Each is `(label, result, error)`: `error` is what the task raised, none where it
        returned `result`, or what `make_pool`'s `broken` made where a process of the
        pool died. A task that ended is no longer counted as running once it is yielded.
        """
        ready, _ = concurrent.futures.wait(
            self._running,
            timeout=seconds,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        for future in ready:
            label = self._running.pop(future)
            result, error = None, None
            try:
                result = future.result()
            except concurrent.futures.BrokenExecutor as raised:
                error = self._told(raised)
            except Exception as raised:
                error = raised
            yield label, result, error

    def _told(self, error):
        """Return what `broken` makes of the error of a pool that broke."""
        from epf.outside import traceback

        return self._broken(f"{type(error).__name__}: {error}", traceback.told(error))
