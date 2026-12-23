"""How a pass's folder is named: by its information set and the day it began."""

from epf.shared.paths import runs

# A pass is named by its information set, in lower case, and the local day and month on
# which it began, `with_price_27-10`, and a lean one carries `_LEAN_PREFIX` in front.
_LEAN_PREFIX = "lean_"


def named_runs(lean, set_name):
    """Return the lean or measurement passes of an information set with a pass's name.

    By order of name. No other folder of `runs(lean, set_name)` is a pass that can be
    continued.
    """
    prefix = _LEAN_PREFIX if lean else ""
    return sorted(runs(lean, set_name).glob(f"{prefix}{set_name.lower()}_??-??"))


def next_run(lean, set_name, day):
    """Return the folder of a pass of an information set that begins on the day `day`.

    A lean one if `lean`.
    """
    prefix = _LEAN_PREFIX if lean else ""
    return runs(lean, set_name) / f"{prefix}{set_name.lower()}_{day:%d-%m}"
