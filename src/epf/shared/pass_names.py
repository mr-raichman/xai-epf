"""How a pass's folder is named: by its information set and the day it began."""

from epf.shared.paths import runs

# A pass is named by its information set, in lower case, and the local day and month on
# which it began, `with_price_27-10`, and a smoke one carries `_SMOKE_PREFIX` in front.
_SMOKE_PREFIX = "assaig_"


def named_runs(smoke, set_name):
    """Return the smoke or measurement passes of an information set with a pass's name.

    By order of name. No other folder of `runs(smoke, set_name)` is a pass that can be
    continued.
    """
    prefix = _SMOKE_PREFIX if smoke else ""
    return sorted(runs(smoke, set_name).glob(f"{prefix}{set_name.lower()}_??-??"))


def next_run(smoke, set_name, day):
    """Return the folder of a pass of an information set that begins on the day `day`.

    A smoke one if `smoke`.
    """
    prefix = _SMOKE_PREFIX if smoke else ""
    return runs(smoke, set_name) / f"{prefix}{set_name.lower()}_{day:%d-%m}"
