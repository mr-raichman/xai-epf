"""How a pass's folder is named: by its information set and the day it began."""

import datetime as dt

from xai_epf.door import Door
from xai_epf.parameters import Lean

# A pass is named by its information set, in lower case, and the local day and month on
# which it began, `with_price_27-10`, and a lean one carries `_LEAN_PREFIX` in front.
_LEAN_PREFIX = "lean_"


def names(door: Door, lean: Lean, set_name: str) -> list[str]:
    """Return the names of the lean or measurement passes of an information set.

    In order. No other folder of `paths.runs(lean, set_name)` is a pass that can be
    continued.
    """
    from xai_epf.shared.paths import runs

    prefix = _LEAN_PREFIX if lean else ""
    named = f"{prefix}{set_name.lower()}_??-??"
    return [path.name for path in door.glob(runs(lean, set_name), named)]


def new_name(lean: Lean, set_name: str, day: dt.date) -> str:
    """Return the name of a pass of an information set that begins on the day `day`.

    A lean one if `lean`.
    """
    prefix = _LEAN_PREFIX if lean else ""
    return f"{prefix}{set_name.lower()}_{day:%d-%m}"
