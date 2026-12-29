"""What is typed by hand: one command, its subjects, and what each of them starts."""

import signal
from collections.abc import Callable, Mapping, Sequence
from types import FunctionType
from typing import NamedTuple, Never

from xai_epf import Refusal, lean
from xai_epf.grammar import Action, Command, Option, Subject, Typed
from xai_epf.inputs.information import SETS
from xai_epf.lean import Lean
from xai_epf.models import families
from xai_epf.runner.make import make, wanted
from xai_epf.system import System
from xai_epf.terminal import commands, stderr


class _Asked(NamedTuple):
    """`family` is none for every one; `answer`, `replace`, `continue` or none."""

    set_name: str
    lean: Lean
    family: list[str] | None
    answer: str | None


# The exit status of a command the person stopped, the one a shell gives a Ctrl+C.
_STOPPED = 130

# An action typed of a pass, and what does it, handed all that is asked of any.
type _Chosen = tuple[FunctionType, Callable[..., bool | None]]


def _timed(step: Callable[..., bool | None], *handed: object) -> bool:
    """Say whether the person stopped the step, which gives false where told no."""
    from xai_epf.terminal.elapsed import Elapsed

    with Elapsed():
        stopped = step(*handed) is False
    stderr.tell("Stopped" if stopped else "Finished")
    return stopped


def _do_download(system: System) -> None:
    from xai_epf.dataset.download import download

    download(system)


def _do_build(system: System, *, downloaded: bool = False) -> None:
    from xai_epf.runner.build import build

    build(system, downloaded=downloaded)


def _do_make(
    system: System,
    set_name: str,
    lean: Lean,
    family: list[str] | None,
    answer: str | None,
) -> bool:
    return make(system, *wanted(set_name, lean, family), answer)


def _do_draw(
    system: System,
    set_name: str,
    lean: Lean,
    _family: list[str] | None,
    _answer: str | None,
) -> None:
    from xai_epf.runner.results import redraw

    redraw(system, set_name, lean)


def _do_prepare(
    system: System,
    set_name: str,
    lean: Lean,
    family: list[str] | None,
    answer: str | None,
) -> bool:
    # First, so that a name that is none is refused before anything is downloaded.
    asked = wanted(set_name, lean, family)
    _do_download(system)
    _notify(system, f"{commands.DATASET} {commands.DOWNLOAD}")
    _do_build(system, downloaded=True)
    _notify(system, commands.DATASET)
    return make(system, *asked, answer)


def _notify(system: System, name: str) -> None:
    from xai_epf import notifier

    try:
        notifier.call(system, name)
    except OSError as error:
        stderr.tell_error(f"could not notify the end of {name}: {error}")


# The grammar runs an action by its function's name: one named otherwise never runs, and
# nothing says so.
def _dataset(system: System, typed: Typed) -> bool:
    return typed.run(_build, system) or typed.run(_download, system)


def _build(system: System) -> bool:
    return _timed(_do_build, system)


def _download(system: System) -> bool:
    return _timed(_do_download, system)


def _pass(system: System, typed: Typed) -> bool:
    chosen: list[_Chosen] = []
    typed.run(_make, chosen)
    typed.run(_draw, chosen)
    typed.run(_prepare, chosen)
    # Each would take its own options.
    if len(chosen) > 1:
        raise Refusal("--draw and --prepare are typed together")
    action, do = chosen[0]
    return _timed(do, system, *_read(typed, action))


def _make(chosen: list[_Chosen]) -> None:
    chosen.append((_make, _do_make))


def _draw(chosen: list[_Chosen]) -> None:
    chosen.append((_draw, _do_draw))


def _prepare(chosen: list[_Chosen]) -> None:
    chosen.append((_prepare, _do_prepare))


def _read(typed: Typed, action: FunctionType) -> _Asked:
    """Read an option the action does not declare as one left out."""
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
    """Leave a word that begins no name as it is: whoever looks it up refuses it."""
    from xai_epf.grammar import expand

    return [expand(word, names) or word for word in words]


def _listing(does: str, values: Mapping[str, str]) -> str:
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

_MAKING = (
    _SET,
    Option(
        "--lean",
        _listing(
            "a lean pass, with a variant's values in place of the measurement's",
            {
                lean.named(number): meaning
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
    import sys

    from xai_epf.grammar import run
    from xai_epf.utils import machine

    signal.signal(signal.SIGINT, _interrupted)
    try:
        return _STOPPED if run(_COMMAND, sys.argv[1:], System()) else 0
    except Refusal as refusal:
        stderr.tell_error(str(refusal))
        return 2
    except (MemoryError, OSError) as error:
        spent = machine.exhausted(error)
        if spent is None:
            raise
        stderr.tell_error(spent)
        return 2
    except KeyboardInterrupt:
        stderr.tell("Stopped")
        return _STOPPED


def _interrupted(*_: object) -> Never:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt
