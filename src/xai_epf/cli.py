"""Everything typed by hand: one command, `xai-epf`, read from its one declaration.

A subject runs under a clock: in a terminal the elapsed time is the last line while the
command runs, written again each second, so that it is seen not to hang.
"""

import time
from collections.abc import Callable
from types import FunctionType
from typing import NamedTuple, Self

from xai_epf import Refusal
from xai_epf.door import Door
from xai_epf.grammar import Action, Command, Option, Subject, Typed
from xai_epf.outside.sys import tell
from xai_epf.parameters import Lean


def _timed(step: Callable[..., None], *handed: object) -> None:
    """Run the step with the elapsed time on the terminal, and say it finished."""
    with _Clock():
        step(*handed)
    tell("Finished")


def _do_download(door: Door) -> None:
    from xai_epf.build import download

    download(door)


def _do_dataset(door: Door) -> None:
    from xai_epf.build import main

    main(door)


# `import xai_epf.run` rather than `from xai_epf import run`: the subject's function is
# `_run`, and `xai_epf.run` is the unit that holds a pass.
def _do_run(
    door: Door, set_name: str, lean: Lean, family: list[str] | None, answer: str | None
) -> None:
    import xai_epf.run

    xai_epf.run.main(door, set_name, lean, family, answer)


def _do_figures(door: Door, set_name: str, lean: Lean) -> None:
    """Draw the figures of the pass of its kind again, the command `xai-epf figures`.

    Of measurement, or lean with `--lean`, of the information set `--set`, and of
    its complete families. It refuses an information set that does not exist, and that
    there is no pass.
    """
    from xai_epf.shared import pass_names, paths
    from xai_epf.shared.family_folders import pass_files
    from xai_epf.shared.figures import draw
    from xai_epf.shared.information_sets import resolved_set

    set_name = resolved_set.resolved(set_name).name
    found = pass_names.names(door, lean, set_name)
    if not found:
        kind = "lean" if lean else "measurement"
        runs = paths.relative(paths.runs(lean, set_name))
        raise Refusal(f"no {kind} pass in {runs}/")
    tell(f"Pass {found[-1]}\n")
    where = paths.runs(lean, set_name) / found[-1]
    draw(door, where, *pass_files.read(door, where))


def _do_start(
    door: Door, set_name: str, lean: Lean, family: list[str] | None, answer: str | None
) -> None:
    steps = (
        ("download", _do_download),
        ("dataset", _do_dataset),
        ("run", lambda door: _do_run(door, set_name, lean, family, answer)),
    )
    for position, (name, step) in enumerate(steps):
        step(door)
        if position < len(steps) - 1:
            _notify(door, name)


def _notify(door: Door, name: str) -> None:
    """Run the program the environment names with the subject's name, if it names one.

    One that cannot be run is told.
    """
    from xai_epf.outside import xai_epf_notify

    try:
        xai_epf_notify.called(door, name)
    except OSError as error:
        tell(f"error: could not notify the end of {name}: {error}")


def _download(door: Door, typed: Typed) -> bool:
    return typed.run(_fetch, door)


def _fetch(door: Door) -> None:
    _timed(_do_download, door)


def _dataset(door: Door, typed: Typed) -> bool:
    return typed.run(_build, door)


def _build(door: Door) -> None:
    _timed(_do_dataset, door)


def _run(door: Door, typed: Typed) -> bool:
    return typed.run(_train, door, typed)


def _train(door: Door, typed: Typed) -> None:
    _timed(_do_run, door, *_read(typed, _train))


def _figures(door: Door, typed: Typed) -> bool:
    return typed.run(_draw, door, typed)


def _draw(door: Door, typed: Typed) -> None:
    asked = _read(typed, _draw)
    _timed(_do_figures, door, asked.set_name, asked.lean)


def _start(door: Door, typed: Typed) -> bool:
    return typed.run(_chain, door, typed)


def _chain(door: Door, typed: Typed) -> None:
    _timed(_do_start, door, *_read(typed, _chain))


class _Arguments(NamedTuple):
    """What the options typed ask of a subject: a field each, as `_read` says."""

    set_name: str
    lean: Lean
    family: list[str] | None
    answer: str | None


def _read(typed: Typed, action: FunctionType) -> _Arguments:
    """Return what the options typed after the subject ask of it, each by its field.

    `set_name` is the information set's name, `lean` the name of the lean variant or
    false for a measurement, `family` the names of the families chosen or none for every
    one, and `answer` `replace`, `continue` or none. An option the subject does not
    declare is never typed, and its field keeps its default. `xai-epf figures` declares
    `--lean` with no value, as its lean pass is one for every variant.
    """
    from xai_epf import parameters

    lean = parameters.variant(*typed.option(action, "--lean"))
    replace = typed.given(action, "--replace")
    if replace and typed.given(action, "--continue"):
        raise Refusal("--replace and --continue are typed together")
    set_name = typed.option(action, "--set")
    if not set_name:
        raise Refusal("--set takes the name of an information set, and none was typed")
    return _Arguments(
        set_name=set_name[0],
        lean=lean if typed.given(action, "--lean") else False,
        family=list(typed.option(action, "--family")) or None,
        answer="replace"
        if replace
        else "continue"
        if typed.given(action, "--continue")
        else None,
    )


_COMMAND = Command(
    "xai-epf",
    (
        Subject(
            "download", _download, "downloads the data from ESIOS", (Action("fetch"),)
        ),
        Subject(
            "dataset",
            _dataset,
            "creates the dataset from the downloaded files, checks it and makes the "
            "outlier study",
            (Action("build"),),
        ),
        Subject(
            "run",
            _run,
            "searches the hyperparameters, trains the models and describes the price "
            "by the protocol of Trebbien et al. (2023)",
            (
                Action(
                    "train",
                    options=(
                        Option(
                            "--set",
                            "the information set of this name in information.py",
                            value="name",
                        ),
                        Option(
                            "--lean",
                            "the values of LEAN in parameters.py, or of LEAN_N with a "
                            "number, in place of the measurement's",
                            value="variant",
                            optional=True,
                        ),
                        Option(
                            "--family",
                            "only these families or models",
                            value="name",
                            many=True,
                        ),
                        Option("--replace", "replaces what is on disk"),
                        Option(
                            "--continue",
                            "continues the pass on disk if it can and, if not, stops",
                        ),
                    ),
                ),
            ),
        ),
        Subject(
            "figures",
            _figures,
            "draws the figures again and writes the numbers of the pass on disk again",
            (
                Action(
                    "draw",
                    options=(
                        Option(
                            "--set",
                            "the information set of this name in information.py",
                            value="name",
                        ),
                        Option(
                            "--lean",
                            "the lean pass, in lean_output/, in place of the "
                            "measurement's",
                        ),
                    ),
                ),
            ),
        ),
        Subject(
            "start",
            _start,
            'runs "download", "dataset" and "run", in order',
            (
                Action(
                    "chain",
                    options=(
                        Option(
                            "--set",
                            "the information set of this name in information.py",
                            value="name",
                        ),
                        Option(
                            "--lean",
                            "the values of LEAN in parameters.py, or of LEAN_N with a "
                            "number, in place of the measurement's",
                            value="variant",
                            optional=True,
                        ),
                        Option("--replace", "replaces what is on disk"),
                        Option(
                            "--continue",
                            "continues the pass on disk if it can and, if not, stops",
                        ),
                    ),
                ),
            ),
        ),
    ),
)


def main() -> int:
    """Run the words typed, with one door built here, and return the exit status.

    It is 0 where they ran, 2 where refused, the machine running out of memory or of
    disk among it, 1 where the person answered no and 130 where stopped with Ctrl+C. A
    subject writes the elapsed time while it runs and at its end, then `Finished`; a
    refusal or a stop is told instead.
    """
    import sys

    from xai_epf import Declined
    from xai_epf.grammar import run
    from xai_epf.outside import errno, signal

    signal.stop_at_interrupt()
    try:
        run(_COMMAND, sys.argv[1:], Door())
    except Refusal as refusal:
        tell(f"error: {refusal}")
        return 2
    except (MemoryError, OSError) as error:
        spent = errno.exhausted(error)
        if spent is None:
            raise
        tell(f"error: {spent}")
        return 2
    except Declined:
        tell("Stopped")
        return 1
    except KeyboardInterrupt:
        tell("Stopped")
        return 130
    return 0


def _elapsed(seconds: float) -> str:
    """Return a duration as `h:mm:ss`."""
    hours, rest = divmod(int(seconds), 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"


class _Clock:
    """The elapsed time of a command, the last line of stderr inside a `with`.

    While it lasts, stderr is the clock, which takes the time out before each write
    and puts it back below when a line ends. On leaving, well or by an exception, it
    leaves the final time and a blank line. Outside a terminal it writes only the
    final one.
    """

    def __init__(self) -> None:
        from xai_epf.outside import sys, threading
        from xai_epf.shared.terminal import live

        self.stderr: sys.Stderr = sys.make_stderr(self.write, self.echoed)
        self.live = live()
        self.lock = threading.make_lock()
        self.ticker: threading.Ticker = threading.make_ticker(self.lock, self._beat)
        # The last two characters written, at the start as after an empty line.
        self.tail = "\n\n"
        # The rows that the time has above its own, or `None` if it is not there.
        self.shown: int | None = None

    def __enter__(self) -> Self:
        self.started = time.monotonic()
        self.stderr.take()
        if self.live:
            with self.lock:
                self._show()
            self.ticker.start()
        return self

    def __exit__(self, *exception: object) -> None:
        self.ticker.stop()
        with self.lock:
            self._hide()
            self.stderr.give()
            self._raw(self._line() + "\n\n")

    def write(self, text: str) -> int:
        with self.lock:
            self._hide()
            self._raw(text)
            self._follow(text)
        return len(text)

    def echoed(self, text: str) -> None:
        """Count `text`, which the terminal wrote itself, as written to the output."""
        with self.lock:
            self._follow(text)

    def _follow(self, text: str) -> None:
        """Write the time below `text`, the last that is written."""
        self.tail = (self.tail + text)[-2:]
        self._show()

    def _line(self) -> str:
        """Return the time, separated by a blank line from what is above."""
        newlines = len(self.tail) - len(self.tail.rstrip("\n"))
        seconds = time.monotonic() - self.started
        return "\n" * (2 - newlines) + f"Elapsed time: {_elapsed(seconds)}"

    def _show(self) -> None:
        """Write the time below, on a terminal and at the start of a line."""
        if self.live and not self.ticker.stopped() and self.tail.endswith("\n"):
            line = self._line()
            self._raw(line)
            self.shown = line.count("\n")

    def _hide(self) -> None:
        """Erase the time and put the cursor back where it was before writing it."""
        from xai_epf.shared.terminal import ERASE_BELOW, UP

        if self.shown is not None:
            # With 0, the code to move the cursor up moves it up one.
            up = UP.format(self.shown) if self.shown else ""
            self._raw("\r" + up + ERASE_BELOW)
            self.shown = None

    def _beat(self) -> None:
        if self.shown is not None:
            self._hide()
            self._show()

    def _raw(self, text: str) -> None:
        self.stderr.raw(text)
