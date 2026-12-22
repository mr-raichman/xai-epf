"""How a task starts in a process of its own, and how those processes end."""

import multiprocessing


def wait_for_parent():
    """Return when the process that started this one is gone."""
    import multiprocessing.connection

    multiprocessing.connection.wait([multiprocessing.parent_process().sentinel])


def terminate_children():
    """Terminate each process this one started that is still running."""
    for worker in multiprocessing.active_children():
        worker.terminate()
