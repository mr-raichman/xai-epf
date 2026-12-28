"""Whether what stands on disk is replaced or gone on with, as the person answers."""

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import NamedTuple

from xai_epf import Refusal, terminal
from xai_epf.door import Door
from xai_epf.lean import Lean
from xai_epf.passes.held import Held
from xai_epf.passes.protocol import on_disk


class Place(NamedTuple):
    """The folder a pass is made in, and what it holds: nothing, of a new one."""

    where: Path
    holds: Held


def where(
    door: Door,
    lean: Lean,
    set_name: str,
    chosen: Collection[str],
    passes: Mapping[Path, Held],
    found: list[on_disk.Standing],
    fingerprints: Mapping[str, str],
    answer: str | None,
) -> Place | None:
    """Return where the pass is made, or `None` where the person said no.

    A new one, once all of `found` is deleted if there is any and the person said yes;
    or, said no, the last of the `passes`, if it can go on and the person says yes to
    that too. `answer` is the option typed that answers both, `replace` or `continue`,
    `None` where they are to be asked.
    """
    from xai_epf.passes import held

    if not found:
        return _new(lean, set_name)
    terminal.tell("\n\n".join(one.line for one in found) + "\n")
    if answer is None and not terminal.interactive():
        raise Refusal(
            "without a terminal, whether what is on disk is replaced cannot be asked"
        )
    # What is on disk may have changed while a person thought.
    waited = answer is None
    if _agreed(door, "Replace what is on disk?", answer, "replace"):
        on_disk.delete(door, found, lean, set_name, waited=waited)
        return _new(lean, set_name)
    if waited:
        passes = on_disk.read(door, lean, set_name)
    last, of_other_code = on_disk.continuable(passes, lean, chosen, fingerprints)
    if last is None:
        return None
    code = " with different code" if of_other_code else ""
    question = f"Continue the pass {last.name}{code}?"
    if not _agreed(door, question, answer, "continue"):
        return None
    return Place(last, held.read(door, last) if waited else passes[last])


def _new(lean: Lean, set_name: str) -> Place:
    import datetime as dt

    from xai_epf.passes import folder

    where = folder.new(lean, set_name, dt.datetime.now().astimezone())
    return Place(where, Held({}, {}, []))


def _agreed(door: Door, question: str, answer: str | None, agreeing: str) -> bool:
    """Say whether the answer is yes: the person's, or that of the option typed.

    Of the options that answer, only `agreeing` says yes to this question.
    """
    asked = f"{question} [y/n] "
    if answer is None:
        said = terminal.yes_or_no(asked)
        door.end_moment()
        if said is None:
            raise Refusal("no answer, what is on disk is kept")
    else:
        said = answer == agreeing
        terminal.tell(f"{asked}{'y' if said else 'n'} (--{answer})")
    terminal.tell("")
    return said
