"""How threads run beside the main one, and wait for each other."""

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager


def background(function: Callable[[], None]) -> None:
    """Call `function` on a thread of its own, which never keeps the process alive."""
    threading.Thread(target=function, daemon=True).start()


def make_lock() -> AbstractContextManager[None]:
    """Return a lock: what one thread at a time may hold, with `with`."""
    return _Lock()


def make_ticker(
    lock: AbstractContextManager[None], beat: Callable[[], None]
) -> "Ticker":
    """Return a ticker that, once started, calls `beat` every second holding `lock`."""
    return Ticker(lock, beat)


class _Lock:
    """What one thread at a time may hold: inside its `with`, no other does."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *exception: object) -> None:
        self._lock.release()


class Ticker:
    """A function called every second on a thread of its own, from `start` to `stop`.

    Each call holds `lock`, as the threads that share it do while they act.
    """

    def __init__(
        self, lock: AbstractContextManager[None], beat: Callable[[], None]
    ) -> None:
        self._lock = lock
        self._beat = beat
        self._stopped = threading.Event()

    def start(self) -> None:
        background(self._run)

    def stop(self) -> None:
        self._stopped.set()

    def stopped(self) -> bool:
        """Say whether `stop` has been called."""
        return self._stopped.is_set()

    def _run(self) -> None:
        while not self._stopped.wait(1):
            with self._lock:
                self._beat()
