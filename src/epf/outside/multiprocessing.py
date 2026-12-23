"""How a task starts in a process of its own, and how those processes end."""


def wait_for_parent() -> None:
    """Return when the process that started this one is gone.

    It fails in one that `multiprocessing` did not start, which has no such process.
    """
    import multiprocessing.connection

    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("no process started this one to wait for")
    multiprocessing.connection.wait([parent.sentinel])


def terminate_children() -> None:
    """Terminate each process this one started that is still running."""
    import multiprocessing

    for worker in multiprocessing.active_children():
        worker.terminate()
