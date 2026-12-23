"""The interpreter: the standard streams the command says and asks by."""

import sys


class _Stderr:
    """The standard error from `take` to `give`, each text written handed to `taker`.

    `taker.write(text)` is called with each text written, and returns its length;
    `taker.echoed(text)`, with each line typed in answer to `asked`, which the terminal
    wrote itself. `raw` writes to the stream that stood before, and any other attribute
    is that stream's.
    """

    def __init__(self, taker):
        self.taker = taker
        self._stream = sys.stderr

    def take(self):
        sys.stderr = self

    def give(self):
        sys.stderr = self._stream

    def write(self, text):
        return self.taker.write(text)

    def flush(self):
        self._stream.flush()

    def raw(self, text):
        self._stream.write(text)
        self._stream.flush()

    def __getattr__(self, name):
        # The rest, like `isatty` and `fileno`, is the real standard error's.
        return getattr(self._stream, name)


def make_stderr(taker):
    """Return the standard error as `taker` takes it, once `take` is called on it."""
    return _Stderr(taker)


def tell(text: str) -> None:
    """Write `text` and a line break to the standard error."""
    print(text, file=sys.stderr)


def write(text):
    """Write `text` to the standard error as it is, and flush it."""
    sys.stderr.write(text)
    sys.stderr.flush()


def asked(question):
    """Write `question` to the standard error and return the line typed in answer.

    The line is empty where the input ends. Where the standard error is taken, as
    `make_stderr` gives it, its taker is told the line: the terminal has already written
    it and its line break, which the taker did not see.
    """
    print(question, end="", file=sys.stderr, flush=True)
    line = sys.stdin.readline()
    if line and isinstance(sys.stderr, _Stderr):
        sys.stderr.taker.echoed(line)
    return line


def interactive():
    """Say whether a question can be answered: input and errors are terminals."""
    return sys.stdin.isatty() and sys.stderr.isatty()


def stderr_is_terminal():
    """Say whether the standard error is a terminal."""
    return sys.stderr.isatty()


def stderr_measured(measure):
    """Return what `measure` answers for the standard error's file descriptor."""
    return measure(sys.stderr.fileno())
