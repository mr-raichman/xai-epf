"""The time a command has taken, kept as the last line of the terminal while it runs.

It is written again each second, so that the command is seen not to hang.
"""

import threading
import time
from collections.abc import Callable
from typing import Self

from xai_epf import terminal


class Elapsed:
    """The clock of a command, inside a `with`.

    While it lasts, the standard error is the clock, which takes the time out before
    each write and puts it back below when a line ends. On leaving, well or by an
    exception, it leaves the final time and a blank line. Outside a terminal it writes
    only the final one.
    """

    def __init__(self) -> None:
        self._stderr = terminal.Stderr(self._write, self._echoed)
        self._live = terminal.live()
        self._lock = threading.Lock()
        self._ticker = _Ticker(self._lock, self._beat)
        # The last two characters written, at the start as after an empty line.
        self._tail = "\n\n"
        # The rows that the time has above its own, or `None` if it is not there.
        self._shown: int | None = None

    def __enter__(self) -> Self:
        self._started = time.monotonic()
        self._stderr.take()
        if self._live:
            with self._lock:
                self._show()
            self._ticker.start()
        return self

    def __exit__(self, *exception: object) -> None:
        self._ticker.stop()
        with self._lock:
            self._hide()
            self._stderr.give()
            self._stderr.raw(self._line() + "\n\n")

    def _write(self, text: str) -> int:
        with self._lock:
            self._hide()
            self._stderr.raw(text)
            self._follow(text)
        return len(text)

    def _echoed(self, text: str) -> None:
        with self._lock:
            self._follow(text)

    def _follow(self, text: str) -> None:
        """Write the time below `text`, the last that is written."""
        self._tail = (self._tail + text)[-2:]
        self._show()

    def _line(self) -> str:
        """Return the time, separated by a blank line from what is above."""
        newlines = len(self._tail) - len(self._tail.rstrip("\n"))
        seconds = time.monotonic() - self._started
        return "\n" * (2 - newlines) + f"Elapsed time: {_written(seconds)}"

    def _show(self) -> None:
        if self._live and not self._ticker.stopped() and self._tail.endswith("\n"):
            line = self._line()
            self._stderr.raw(line)
            self._shown = line.count("\n")

    def _hide(self) -> None:
        if self._shown is not None:
            self._stderr.raw(terminal.erasing(self._shown))
            self._shown = None

    def _beat(self) -> None:
        if self._shown is not None:
            self._hide()
            self._show()


class _Ticker:
    """A function called every second on a thread of its own, from `start` to `stop`.

    Each call holds `lock`, as the threads that share it do while they act.
    """

    def __init__(self, lock: threading.Lock, beat: Callable[[], None]) -> None:
        self._lock = lock
        self._beat = beat
        self._stopped = threading.Event()

    def start(self) -> None:
        # A daemon, which never keeps the process alive.
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._stopped.set()

    def stopped(self) -> bool:
        return self._stopped.is_set()

    def _run(self) -> None:
        while not self._stopped.wait(1):
            with self._lock:
                self._beat()


def _written(seconds: float) -> str:
    """Return a duration as `h:mm:ss`."""
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"
