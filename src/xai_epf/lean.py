"""How a lean pass's variant is typed, and the values each variant gives a pass."""

from collections.abc import Sequence
from typing import Any, Literal

from xai_epf import Refusal, parameters

_PREFIX = "LEAN"

# Which kind a pass or a search is: the name of its lean variant, or false of a
# measurement.
type Lean = str | Literal[False]


def flag(variant: str) -> str:
    return f"--lean {_number(variant)}".strip()


def _number(variant: str) -> str:
    return variant.removeprefix(_PREFIX).removeprefix("_")


def variant(number: str = "") -> str:
    if not number:
        return _PREFIX
    if not number.isdigit():
        raise Refusal(f"a lean variant is chosen by its number, and {number} is none")
    return f"{_PREFIX}_{number}"


def meanings() -> dict[str, str]:
    return {
        _number(name): ", ".join(f"{value} {given}" for value, given in values.items())
        for name, values in _variants().items()
    }


def chosen(lean: Lean, read: Sequence[str]) -> dict[str, Any]:
    """`read` are the names whoever asks reads.

    A variant that changes another is refused: it would change nothing, and the record
    of the pass would say it changed.
    """
    declared = {
        name: value
        for name, value in vars(parameters).items()
        if name.isupper() and not name.startswith(("_", _PREFIX))
    }
    variants = _variants()
    if not lean:
        return declared
    if lean not in variants:
        raise Refusal(f"{lean} does not exist")
    unread = [name for name in variants[lean] if name not in read]
    if unread:
        changed = (
            f"{unread[0]}, which no command reads from a variant"
            if len(unread) == 1
            else f"{len(unread)} values no command reads from a variant, the first "
            f"{unread[0]}"
        )
        raise Refusal(
            f"{lean} changes {changed}; those read from one: {', '.join(read)}"
        )
    return declared | variants[lean]


def _variants() -> dict[str, dict[str, Any]]:
    return {
        name: value
        for name, value in vars(parameters).items()
        if name.startswith(_PREFIX)
    }
