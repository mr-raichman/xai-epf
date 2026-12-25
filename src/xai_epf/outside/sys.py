"""The interpreter: the standard streams the command says and asks by."""

import sys
from collections.abc import Callable


class Stderr:
    """The standard error from `take` to `give`, each text written handed elsewhere.

    `written(text)` is called with each text written, and returns its length;
    `echoed(text)`, with each line typed in answer to `asked`, which the terminal wrote
    itself. `raw` writes to the stream that stood before, and any other attribute is
    that stream's.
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


def make_stderr(written: Callable[[str], int], echoed: Callable[[str], None]) -> Stderr:
    """Return the standard error as `written` and `echoed` take it, once it is taken."""
    return Stderr(written, echoed)


def tell(text: str) -> None:
    """Write `text` and a line break to the standard error."""
    print(text, file=sys.stderr)


def write(text: str) -> None:
    """Write `text` to the standard error as it is, and flush it."""
    sys.stderr.write(text)
    sys.stderr.flush()


def asked(question: str) -> str:
    """Write `question` to the standard error and return the line typed in answer.

    The line is empty where the input ends. Where the standard error is taken, as
    `make_stderr` gives it, whoever took it is told the line: the terminal has already
    written it and its line break, which it did not see.
    """
    print(question, end="", file=sys.stderr, flush=True)
    line = sys.stdin.readline()
    if line and isinstance(sys.stderr, Stderr):
        sys.stderr.echoed(line)
    return line


def interactive() -> bool:
    """Say whether a question can be answered: input and errors are terminals."""
    return sys.stdin.isatty() and sys.stderr.isatty()


def stderr_is_terminal() -> bool:
    """Say whether the standard error is a terminal."""
    return sys.stderr.isatty()


def stderr_measured(measure: Callable[[int], int]) -> int:
    """Return what `measure` answers for the standard error's file descriptor."""
    return measure(sys.stderr.fileno())
