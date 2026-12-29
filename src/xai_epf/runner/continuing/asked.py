"""Whether what stands on disk is replaced or gone on with, as the person answers."""

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import NamedTuple

from xai_epf import Refusal
from xai_epf.lean import Lean
from xai_epf.passes.held import Held
from xai_epf.runner.continuing import on_disk
from xai_epf.system import System
from xai_epf.terminal import stderr


class Place(NamedTuple):
    where: Path
    holds: Held
    continued: bool


def where(
    system: System,
    lean: Lean,
    set_name: str,
    chosen: Collection[str],
    passes: Mapping[Path, Held],
    found: list[on_disk.Standing],
    fingerprints: Mapping[str, str],
    answer: str | None,
) -> Place | None:
    """Return `None` where the person says no.

    `answer` is the option typed, `replace` or `continue`, and `None` to ask the person.
    With `continue`, a pass whose `chosen` families are complete is returned too.
    """
    from xai_epf.passes import held

    if not found:
        return _new(lean, set_name)
    stderr.tell("\n\n".join(one.line for one in found) + "\n")
    if answer is None and not stderr.interactive():
        raise Refusal(
            "without a terminal, whether what is on disk is replaced cannot be asked"
        )
    # What is on disk may have changed while a person thought.
    waited = answer is None
    if _agreed(system, "Replace what is on disk?", answer, "replace"):
        on_disk.delete(system, found, lean, set_name)
        return _new(lean, set_name)
    if waited:
        passes = on_disk.read(system, lean, set_name)
    last, of_other_code = on_disk.continuable(passes, lean, fingerprints)
    if last is None:
        return None
    if set(chosen) <= set(passes[last].complete):
        return None if waited else Place(last, passes[last], continued=True)
    on_disk.refuse_studies(system, found, waited=waited)
    code = " with different code" if of_other_code else ""
    question = f"Continue the pass {last.name}{code}?"
    if not _agreed(system, question, answer, "continue"):
        return None
    holds = held.read(system, last) if waited else passes[last]
    return Place(last, holds, continued=True)


def _new(lean: Lean, set_name: str) -> Place:
    import datetime as dt

    from xai_epf.passes import folder

    where = folder.new(lean, set_name, dt.datetime.now().astimezone())
    return Place(where, Held({}, {}, []), continued=False)


def _agreed(system: System, question: str, answer: str | None, agreeing: str) -> bool:
    asked = f"{question} [y/n] "
    if answer is None:
        said = stderr.yes_or_no(asked)
        system.end_moment()
        if said is None:
            raise Refusal("no answer, what is on disk is kept")
    else:
        said = answer == agreeing
        stderr.tell(f"{asked}{'y' if said else 'n'} (--{answer})")
    stderr.tell("")
    return said
