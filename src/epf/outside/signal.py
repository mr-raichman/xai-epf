"""How a running process is told to stop: the interrupt of Ctrl+C."""

import signal
from typing import Never


def ignore_interrupt() -> None:
    """Make this process take no notice of an interrupt."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def stop_at_interrupt() -> None:
    """Make the first interrupt raise `KeyboardInterrupt`, and the next ones none."""
    signal.signal(signal.SIGINT, _stopped)


def _stopped(*_: object) -> Never:
    ignore_interrupt()
    raise KeyboardInterrupt
