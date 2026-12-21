"""The operating system: a process's variables, descriptors, load and end."""

import os


def variable(name):
    """Return the value of the environment variable `name`, or `None` if unset."""
    return os.environ.get(name)


def default_variable(name, value):
    """Set the environment variable `name` to `value` if it is not set."""
    os.environ.setdefault(name, value)


def set_variables(variables):
    """Set each variable of `variables`, which the processes it starts inherit."""
    os.environ.update(variables)


def machine_load():
    """Torna les tres càrregues mitjanes de la màquina, o `None` a Windows.

    Windows no en dona cap.
    """
    return os.getloadavg() if hasattr(os, "getloadavg") else None


def append_output_to(log):
    """Append what this process writes, output and errors, to the file `log`.

    It is done at the descriptors, so that what a C library writes goes too.
    """
    with open(log, "a", encoding="utf-8") as handle:
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)


def terminal_columns(descriptor):
    """Return the width of the terminal the file descriptor is, in columns.

    It is 0 for a terminal that does not say its width.
    """
    return os.get_terminal_size(descriptor).columns


def on_windows():
    """Say whether the operating system is Windows."""
    return os.name == "nt"


def exit_now(status):
    """End this process at once, with `status`, running nothing of its shutdown."""
    os._exit(status)
