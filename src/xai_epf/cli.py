"""What is typed by hand: one command, its subjects, and what each of them starts."""

import signal
from collections.abc import Callable, Mapping, Sequence
from types import FunctionType
from typing import NamedTuple, Never

from xai_epf import Refusal, commands, lean, terminal
from xai_epf.door import Door
from xai_epf.grammar import Action, Command, Option, Subject, Typed
from xai_epf.information import SETS
from xai_epf.lean import Lean
from xai_epf.passes.models import families
from xai_epf.passes.protocol.make import make, wanted


class _Asked(NamedTuple):
    """What the options typed ask of an action.

    `family` is the families or models chosen, none for every one; `answer`, `replace`,
    `continue` or none.
    """

    set_name: str
    lean: Lean
    family: list[str] | None
    answer: str | None


# The exit status of a command the person stopped.
_STOPPED = 130

# An action typed of a pass, and what does it, handed all that is asked of any.
type _Chosen = tuple[FunctionType, Callable[..., bool | None]]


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


def _do_build(door: Door, *, downloaded: bool = False) -> None:
    from xai_epf.dataset.build import build

    build(door, downloaded=downloaded)


def _do_make(
    door: Door, set_name: str, lean: Lean, family: list[str] | None, answer: str | None
) -> bool:
    return make(door, *wanted(set_name, lean, family), answer)


def _do_draw(
    door: Door,
    set_name: str,
    lean: Lean,
    _family: list[str] | None,
    _answer: str | None,
) -> None:
    from xai_epf.passes.results import redraw

    redraw(door, set_name, lean)


def _do_prepare(
    door: Door, set_name: str, lean: Lean, family: list[str] | None, answer: str | None
) -> bool:
    """Do the whole chain, a name typed that is none refused before any of it."""
    asked = wanted(set_name, lean, family)
    _do_download(door)
    _notify(door, f"{commands.DATASET} {commands.DOWNLOAD}")
    _do_build(door, downloaded=True)
    _notify(door, commands.DATASET)
    return make(door, *asked, answer)


def _notify(door: Door, name: str) -> None:
    from xai_epf import notifier

    try:
        notifier.call(door, name)
    except OSError as error:
        terminal.tell_error(f"could not notify the end of {name}: {error}")


def _dataset(door: Door, typed: Typed) -> bool:
    return typed.run(_build, door) or typed.run(_download, door)


def _build(door: Door) -> bool:
    return _timed(_do_build, door)


def _download(door: Door) -> bool:
    return _timed(_do_download, door)


def _pass(door: Door, typed: Typed) -> bool:
    """Do the action typed, or none where two are: each would take its own options."""
    chosen: list[_Chosen] = []
    typed.run(_make, chosen)
    typed.run(_draw, chosen)
    typed.run(_prepare, chosen)
    if len(chosen) > 1:
        raise Refusal("--draw and --prepare are typed together")
    action, do = chosen[0]
    return _timed(do, door, *_read(typed, action))


def _make(chosen: list[_Chosen]) -> None:
    chosen.append((_make, _do_make))


def _draw(chosen: list[_Chosen]) -> None:
    chosen.append((_draw, _do_draw))


def _prepare(chosen: list[_Chosen]) -> None:
    chosen.append((_prepare, _do_prepare))


def _read(typed: Typed, action: FunctionType) -> _Asked:
    """Return what the options typed ask of an action.

    An option the action does not declare is never typed, and is read as one left out.
    """
    numbers = _whole(typed.option(action, "--lean"), tuple(lean.meanings()))
    variant = lean.variant(*numbers)
    replace = typed.given(action, "--replace")
    if replace and typed.given(action, commands.CONTINUE):
        raise Refusal("--replace and --continue are typed together")
    set_name = _whole(typed.option(action, "--set"), tuple(SETS))
    if not set_name:
        raise Refusal("--set takes the name of an information set, and none was typed")
    return _Asked(
        set_name=set_name[0],
        lean=variant if typed.given(action, "--lean") else False,
        family=_whole(typed.option(action, "--family"), tuple(families.meanings()))
        or None,
        answer="replace"
        if replace
        else "continue"
        if typed.given(action, commands.CONTINUE)
        else None,
    )


def _whole(words: Sequence[str], names: Sequence[str]) -> list[str]:
    """Return each word typed as the name it begins, or as it is where it begins none.

    What looks up a word that is no name refuses it, in words of its own.
    """
    from xai_epf.grammar import expand

    return [expand(word, names) or word for word in words]


def _listing(does: str, values: Mapping[str, str]) -> str:
    """Return what the help says of an option that takes one of some `values`."""
    return "\n".join(
        [f"{does}:", *(f"    {name}: {meaning}" for name, meaning in values.items())]
    )


_SET = Option(
    "--set",
    _listing(
        "the information set, what a model may read",
        {name: declared.meaning for name, declared in SETS.items()},
    ),
    value="name",
)

# What a pass is made by, alone or once the dataset is there.
_MAKING = (
    _SET,
    Option(
        "--lean",
        _listing(
            "a lean pass, with a variant's values in place of the measurement's",
            {
                number or "with no number": meaning
                for number, meaning in lean.meanings().items()
            },
        ),
        value="variant",
        optional=True,
    ),
    Option(
        "--family",
        _listing("only this family or model, typed once for each", families.meanings()),
        value="name",
        many=True,
    ),
    Option("--replace", "replaces what is on disk"),
    Option(
        commands.CONTINUE, "continues the pass on disk if it can and, if not, stops"
    ),
)

_COMMAND = Command(
    "xai-epf",
    (
        Subject(
            commands.DATASET,
            _dataset,
            "creates the dataset from the downloaded files, checks it and makes the "
            "outlier study",
            (
                Action("build"),
                Action(commands.DOWNLOAD, "downloads the data from ESIOS", bare=False),
            ),
        ),
        Subject(
            "pass",
            _pass,
            "carries out the protocol of Trebbien et al. (2023) with one information "
            "set: searches the hyperparameters, trains the models and describes the "
            "price",
            (
                Action("make", options=_MAKING),
                Action(
                    "--draw",
                    "draws the figures and writes the tables of the pass on disk "
                    "again, making no pass",
                    bare=False,
                    options=(
                        _SET,
                        Option(
                            "--lean",
                            "the lean pass, in output/lean/, in place of the "
                            "measurement",
                        ),
                    ),
                ),
                Action(
                    "--prepare",
                    "downloads the data and creates the dataset, then makes the pass",
                    bare=False,
                    options=_MAKING,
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
        return _STOPPED if run(_COMMAND, sys.argv[1:], Door()) else 0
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
        return _STOPPED


def _interrupted(*_: object) -> Never:
    """Stop at the first Ctrl+C, and take no notice of the next ones."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt
