"""Whether what stands on disk is replaced or gone on with, as the person answers."""

from collections.abc import Collection, Mapping
from pathlib import Path

from xai_epf import Refusal, terminal
from xai_epf.door import Door
from xai_epf.lean import Lean
from xai_epf.passes.protocol import on_disk


def where(
    door: Door,
    lean: Lean,
    set_name: str,
    chosen: Collection[str],
    found: list[on_disk.Standing],
    fingerprints: Mapping[str, str],
    answer: str | None,
) -> Path | None:
    """Return the folder the pass is made in, or `None` where the person said no.

    A new one, once all of `found` is deleted if there is any and the person said yes;
    or, said no, the last pass, if it can go on and the person says yes to that too.
    `answer` is the option typed that answers both, `replace` or `continue`, `None`
    where they are to be asked.
    """
    if not found:
        return _new(lean, set_name)
    terminal.tell("\n\n".join(one.line for one in found) + "\n")
    if answer is None and not terminal.interactive():
        raise Refusal(
            "without a terminal, whether what is on disk is replaced cannot be asked"
        )
    if _agreed(door, "Replace what is on disk?", answer, "replace"):
        on_disk.delete(door, found, lean, set_name)
        return _new(lean, set_name)
    last, of_other_code = on_disk.continuable(
        door, lean, set_name, chosen, fingerprints
    )
    if last is None:
        return None
    code = " with different code" if of_other_code else ""
    question = f"Continue the pass {last.name}{code}?"
    return last if _agreed(door, question, answer, "continue") else None


def _new(lean: Lean, set_name: str) -> Path:
    import datetime as dt

    from xai_epf.passes import folder

    return folder.new(lean, set_name, dt.datetime.now().astimezone())


def _agreed(door: Door, question: str, answer: str | None, agreeing: str) -> bool:
    """Say whether the answer is yes: the person's, or that of the option typed.

    Of the options that answer, only `agreeing` says yes to this question.
    """
    asked = f"{question} [y/n] "
    if answer is None:
        said = terminal.yes_or_no(asked)
        # What is on disk may have changed while the person thought.
        door.end_moment()
        if said is None:
            raise Refusal("no answer, what is on disk is kept")
    else:
        said = answer == agreeing
        terminal.tell(f"{asked}{'y' if said else 'n'} (--{answer})")
    terminal.tell("")
    return said
