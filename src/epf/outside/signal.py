"""How a running process is told to stop: the interrupt of Ctrl+C."""

import signal


def ignore_interrupt():
    """Make this process take no notice of an interrupt."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def stop_at_interrupt():
    """Make the first interrupt raise `KeyboardInterrupt`, and the next ones none."""
    signal.signal(signal.SIGINT, _stopped)


def _stopped(signum, frame):
    ignore_interrupt()
    raise KeyboardInterrupt
