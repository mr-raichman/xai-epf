"""A terminal a person types at, for the steps whose command asks for one."""

import os
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

# Where the stand-ins are, for a step whose command has one.
STAND_INS = Path(__file__).with_name("stand_ins")

_ROWS = 50
# What the study writes to a terminal beside text: up some lines, and erase from there.
_UP = re.compile(r"\x1b\[(\d+)A")
_ERASE = "\x1b[J"
_CODES = re.compile(r"(\x1b\[\d*[AJ]|\r|\n)")
# The last line while a command runs, written again each second.
_TIME = re.compile(r"Elapsed time: .*")


def typed(
    words: str,
    *answers: str,
    until: str = "",
    meanwhile: Callable[[], object] | None = None,
    columns: int = 100,
    environment: Mapping[str, str] | None = None,
) -> str:
    """Return what a terminal shows once a command typed there ends, and its status.

    Each of the `answers` is typed at a question, in order; past the last, the input
    ends, as by a Ctrl+D. A Ctrl+C is typed once `until` is written, where it says any.
    `meanwhile` is done while the first question waits.
    The terminal has some `columns`, and the command the `environment` beside its own.
    """
    written, status = _ran(words, answers, until, meanwhile, columns, environment or {})
    *_, last = _screens(written)
    return f"{last}exit {status}\n"


def watched(words: str, *answers: str, below: str, columns: int = 100) -> str:
    """Return each thing a terminal shows below a line while a command runs, in order.

    The line is that which opens as `below`. The time is not told, nor what is shown
    again as it was.
    """
    written, _ = _ran(words, answers, "", None, columns, {})
    shown: list[str] = []
    for screen in _screens(written):
        _, found, under = screen.partition(f"\n{below}")
        # Whole once its last line is the time, which each write puts back.
        if not found or not _TIME.fullmatch(under.rpartition("\n")[2]):
            continue
        told = _TIME.sub("", under.partition("\n")[2]).strip("\n")
        if told not in shown[-1:]:
            shown.append(told)
    return "".join(f"{told}\n\n" for told in shown)


def _ran(
    words: str,
    answers: tuple[str, ...],
    until: str,
    meanwhile: Callable[[], object] | None,
    columns: int,
    environment: Mapping[str, str],
) -> tuple[str, int]:
    """Return all a command typed at a terminal writes there, and its status."""
    import fcntl
    import pty
    import signal
    import struct
    import subprocess
    import sys
    import termios

    ours, theirs = pty.openpty()
    fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("4H", _ROWS, columns, 0, 0))
    name, *others = words.split()
    process = subprocess.Popen(
        [Path(sys.executable).with_name(name), *others],
        stdin=theirs,
        stdout=theirs,
        stderr=theirs,
        start_new_session=True,
        env={**os.environ, **environment},
    )
    os.close(theirs)
    left = [*(f"{each}\n".encode() for each in answers), b"\x04"]
    written = b""
    asked = 0
    while told := _read(ours):
        written += told
        # Typed once it is asked for: before, it would be echoed over what is written.
        if left and written.count(b"[y/n] ") > asked:
            asked += 1
            if meanwhile is not None:
                meanwhile()
                meanwhile = None
            os.write(ours, left.pop(0))
        if until and until.encode() in written:
            # As a terminal does, to all that the command started too.
            os.killpg(process.pid, signal.SIGINT)
            until = ""
    os.close(ours)
    return written.decode(), process.wait()


def _read(terminal: int) -> bytes:
    """Read what was written, nothing once the command has closed its side."""
    try:
        return os.read(terminal, 65536)
    except OSError:
        return b""


def _screens(written: str) -> Iterator[str]:
    """Yield what a terminal shows each time something is to be erased, and at the end.

    What is written again stands in its place.
    """
    lines = [""]
    row = 0
    for piece in _CODES.split(written):
        if up := _UP.fullmatch(piece):
            yield "\n".join(lines)
            row -= int(up[1])
        elif piece == _ERASE:
            del lines[row + 1 :]
            lines[row] = ""
        elif piece == "\n":
            row += 1
            if row == len(lines):
                lines.append("")
        elif piece != "\r":
            lines[row] += piece
    yield "\n".join(lines)
