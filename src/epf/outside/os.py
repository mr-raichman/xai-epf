"""The operating system: its name, its load, a terminal's width, a process's end."""

import os
from typing import Never


def machine_load() -> tuple[float, float, float] | None:
    """Return the three load averages of the machine, or `None` on Windows.

    Windows gives none.
    """
    return os.getloadavg() if hasattr(os, "getloadavg") else None


def terminal_columns(descriptor: int) -> int:
    """Return the width of the terminal the file descriptor is, in columns.

    It is 0 for a terminal that does not say its width.
    """
    return os.get_terminal_size(descriptor).columns


def on_windows() -> bool:
    """Say whether the operating system is Windows."""
    return os.name == "nt"


def exit_now(status: int) -> Never:
    """End this process at once, with `status`, running nothing of its shutdown."""
    os._exit(status)
