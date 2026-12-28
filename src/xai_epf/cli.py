"""What is typed by hand: one command, its subjects, and what each of them starts."""

import signal
from collections.abc import Callable
from types import FunctionType
from typing import NamedTuple, Never

from xai_epf import Refusal, commands, terminal
from xai_epf.door import Door
from xai_epf.grammar import Action, Command, Option, Subject, Typed
from xai_epf.lean import Lean


def _timed(step: Callable[..., bool | None], *handed: object) -> bool:
    """Do a step under the clock, tell how it ended, and return whether it stopped.

    It did where it gives false: the person said no.
    """
    from xai_epf.elapsed import Elapsed

    with Elapsed():
        stopped = step(*handed) is False
    terminal.tell("Stopped" if stopped else "Finished")
    return stopped


def _do_download(door: Door) -> None:
    from xai_epf.dataset.download import download

    download(door)


def _do_dataset(door: Door) -> None:
    from xai_epf.dataset.build import build

    build(door)


def _do_run(
    door: Door, set_name: str, lean: Lean, family: list[str] | None, answer: str | None
) -> bool:
    from xai_epf.passes.protocol.make import make

    return make(door, set_name, lean, family, answer)


def _do_figures(door: Door, set_name: str, lean: Lean) -> None:
    from xai_epf.passes.results import redraw

    redraw(door, set_name, lean)


def _do_start(
    door: Door, set_name: str, lean: Lean, family: list[str] | None, answer: str | None
) -> bool:
    for name, step in (
        (commands.DOWNLOAD, _do_download),
        (commands.DATASET, _do_dataset),
    ):
        step(door)
        _notify(door, name)
    return _do_run(door, set_name, lean, family, answer)


def _notify(door: Door, name: str) -> None:
    from xai_epf import notifier

    try:
        notifier.call(door, name)
    except OSError as error:
        terminal.tell_error(f"could not notify the end of {name}: {error}")


def _download(door: Door, typed: Typed) -> bool:
    return typed.run(_fetch, door)


def _fetch(door: Door) -> bool:
    return _timed(_do_download, door)


def _dataset(door: Door, typed: Typed) -> bool:
    return typed.run(_build, door)


def _build(door: Door) -> bool:
    return _timed(_do_dataset, door)


def _run(door: Door, typed: Typed) -> bool:
    return typed.run(_train, door, typed)


def _train(door: Door, typed: Typed) -> bool:
    return _timed(_do_run, door, *_read(typed, _train))


def _figures(door: Door, typed: Typed) -> bool:
    return typed.run(_draw, door, typed)


def _draw(door: Door, typed: Typed) -> bool:
    asked = _read(typed, _draw)
    return _timed(_do_figures, door, asked.set_name, asked.lean)


def _start(door: Door, typed: Typed) -> bool:
    return typed.run(_chain, door, typed)


def _chain(door: Door, typed: Typed) -> bool:
    return _timed(_do_start, door, *_read(typed, _chain))


class _Arguments(NamedTuple):
    """What the options typed ask of a subject.

    `family` is the families or models chosen, none for every one; `answer`, `replace`,
    `continue` or none.
    """

    set_name: str
    lean: Lean
    family: list[str] | None
    answer: str | None


def _read(typed: Typed, action: FunctionType) -> _Arguments:
    """Return what the options typed after the subject ask of it.

    An option the subject does not declare is never typed, and is read as one left out.
    """
    from xai_epf.lean import variant

    lean = variant(*typed.option(action, "--lean"))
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
            commands.DOWNLOAD,
            _download,
            "downloads the data from ESIOS",
            (Action("fetch"),),
        ),
        Subject(
            commands.DATASET,
            _dataset,
            "creates the dataset from the downloaded files, checks it and makes the "
            "outlier study",
            (Action("build"),),
        ),
        Subject(
            commands.RUN,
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
            commands.FIGURES,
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
            commands.START,
            _start,
            f'runs "{commands.DOWNLOAD}", "{commands.DATASET}" and "{commands.RUN}", '
            "in order",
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
    """Run the words typed, with one door built here, and return the exit status."""
    import sys

    from xai_epf import machine
    from xai_epf.grammar import run

    signal.signal(signal.SIGINT, _interrupted)
    try:
        return 1 if run(_COMMAND, sys.argv[1:], Door()) else 0
    except Refusal as refusal:
        terminal.tell_error(str(refusal))
        return 2
    except (MemoryError, OSError) as error:
        spent = machine.exhausted(error)
        if spent is None:
            raise
        terminal.tell_error(spent)
        return 2
    except KeyboardInterrupt:
        terminal.tell("Stopped")
        return 130


def _interrupted(*_: object) -> Never:
    """Stop at the first Ctrl+C, and take no notice of the next ones."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt
