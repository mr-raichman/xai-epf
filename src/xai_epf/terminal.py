"""The terminal a command speaks to and asks by, and how text is rewritten there.

It is the standard error; what is written again in its place is erased by the cursor's
codes.
"""

import os
import sys
from collections.abc import Callable

# Each moves the cursor, or acts from where it is: up n lines, and to the end of the
# screen.
_UP = "\x1b[{}A"
_ERASE_BELOW = "\x1b[J"


class Stderr:
    """The standard error from `take` to `give`, each text written handed elsewhere.

    `written(text)` is called with each text written, and returns its length;
    `echoed(text)`, with each line typed in answer to a question, which the terminal
    wrote itself.
    """

    def __init__(
        self, written: Callable[[str], int], echoed: Callable[[str], None]
    ) -> None:
        self._written, self.echoed = written, echoed
        self._stream = sys.stderr

    def take(self) -> None:
        sys.stderr = self

    def give(self) -> None:
        sys.stderr = self._stream

    def write(self, text: str) -> int:
        return self._written(text)

    def flush(self) -> None:
        self._stream.flush()

    def raw(self, text: str) -> None:
        self._stream.write(text)
        self._stream.flush()

    def __getattr__(self, name: str) -> object:
        # The rest, like `isatty` and `fileno`, is the real standard error's.
        return getattr(self._stream, name)


def tell(text: str) -> None:
    print(text, file=sys.stderr)


def tell_error(text: str) -> None:
    from xai_epf.wording import error

    tell(error(text))


def write(text: str) -> None:
    sys.stderr.write(text)
    sys.stderr.flush()


def yes_or_no(question: str) -> bool | None:
    """Ask until the answer is `y` or `n`; `None` where the input ends with neither."""
    while True:
        line = _asked(question)
        if not line:
            return None
        answer = line.strip().lower()
        if answer in ("y", "n"):
            return answer == "y"


def _asked(question: str) -> str:
    """Return the line typed in answer, empty where the input ends."""
    print(question, end="", file=sys.stderr, flush=True)
    line = sys.stdin.readline()
    if line and isinstance(sys.stderr, Stderr):
        sys.stderr.echoed(line)
    return line


def interactive() -> bool:
    """Say whether a question can be answered."""
    return sys.stdin.isatty() and sys.stderr.isatty()


def live() -> bool:
    """Say whether what is written can be erased and written again in its place."""
    if not sys.stderr.isatty():
        return False
    return os.name != "nt" or _enable_codes()


def _enable_codes() -> bool:
    """Make the Windows console act on the cursor's codes, and say whether it does."""
    import ctypes

    kernel32 = ctypes.windll.kernel32
    # STD_ERROR_HANDLE, the standard error.
    handle = kernel32.GetStdHandle(-12)
    mode = ctypes.c_uint32()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    # ENABLE_VIRTUAL_TERMINAL_PROCESSING; zero means that the console does not support
    # it.
    return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))


def columns() -> int:
    """Return the terminal's width, 0 for one that does not say it."""
    return os.get_terminal_size(sys.stderr.fileno()).columns


def erasing(rows: int) -> str:
    """Return what erases the text that starts `rows` lines above the cursor's."""
    # With 0, the code to move the cursor up moves it up one.
    return "\r" + (_UP.format(rows) if rows else "") + _ERASE_BELOW
