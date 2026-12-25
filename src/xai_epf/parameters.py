"""The values chosen for the whole project, and the lean variants that replace some.

They are a measurement's, and a lean pass changes those of its variant. Each is a name
of this module in capitals with no underscore before it, which is how `chosen` finds
them all for a pass to save in each family's record.
"""

import datetime as dt
from collections.abc import Sequence
from typing import Any, Literal

from xai_epf import Refusal

### Period and partition ###

# The period that is described, from the first day of the D+1 forecasts to the last
# Monday of the downloaded data, in weeks from Tuesday to Monday. Every choice is made
# within it.
DEVELOPMENT = (dt.date(2019, 1, 1), dt.date(2026, 9, 28))

# Percentages of the weeks that go to training, to validation and to test, those of
# Trebbien et al. (2023).
SHARES = (48, 32, 20)

# One partition per seed: twice the ten of Trebbien et al. (2023), so that their test
# weeks cover nearly the whole period.
SEEDS = tuple(range(20))


### Fit and search ###

# The seed that every random choice of the project comes from, by `seeded`.
PROJECT_SEED = 0

# Trials of the search of each family at each seed: with `None`, its own, the whole grid
# of the tree and of the elastic net and 100 of the network; a number, that of a lean
# pass, limits them all.
TRIALS: int | None = None

# The best different configurations of each seed that are explained: Trebbien et al.
# (2023) keep the ten best.
BEST = 10


### Explanation ###

# Test days of each seed that are explained, counted from the first. `None` means all
# of them, the whole protocol.
EXPLAINED_DAYS: int | None = None

# Explained rows of each seed over which the interactions of the tree are computed,
# chosen at random with the seed: with 2000, the three strongest partners of each series
# are those of all the rows in 96.4 % of the samples or more, in one seed.
INTERACTION_ROWS = 2000


### Processes ###

# How many processes do the trials and the fits of a pass at once.
WORKERS = 4

# The threads of each process, always the same: with others a fit gives other
# numbers, and with these a pass gives the same ones however many the processes are.
THREADS = 4


### Lean variants ###

# What a lean pass puts in place of the measurement's values, and nothing more, in
# variants: each dictionary named `_LEAN`, or `_LEAN_` and a number, and listed in
# `_LEANS` by its name without the underscore, is chosen by the option `--lean`, or
# `--lean 1` with its number. The seeds of each are among those that make the neural
# network's first trials cheap, as long as they do not change its space or the sampler's
# seed, and the three sets share none, because a pass extends any lean study it finds.

# The fastest, to compare two passes byte by byte and see that the code does not fail:
# two seeds of two configurations, the least that makes each number between seeds and
# within one.
_LEAN = {"SEEDS": (3, 11), "TRIALS": 2, "EXPLAINED_DAYS": 7}
# Enough to judge whether a figure is worth it.
_LEAN_1 = {"SEEDS": (2, 16, 18), "TRIALS": 6, "BEST": 3, "EXPLAINED_DAYS": 30}
# Enough to see the direction and the evident relations, without being a measurement.
_LEAN_2 = {"SEEDS": (1, 4, 17), "TRIALS": 20, "BEST": 5}

# Each variant by its name, the one `--lean` chooses.
_LEANS = {"LEAN": _LEAN, "LEAN_1": _LEAN_1, "LEAN_2": _LEAN_2}

# Which kind a pass or a search is: the name of its lean variant, or false of a
# measurement.
type Lean = str | Literal[False]


def flag(variant: str) -> str:
    """Return what is typed to choose a lean variant: `--lean 1` for `LEAN_1`."""
    return f"--lean {variant.removeprefix('LEAN').removeprefix('_')}".strip()


def variant(number: str = "") -> str:
    """Return the name of the lean variant a number chooses, `LEAN` with none.

    Refuse what is not a number.
    """
    if not number:
        return "LEAN"
    if not number.isdigit():
        raise Refusal(f"a lean variant is chosen by its number, and {number} is none")
    return f"LEAN_{number}"


def chosen(lean: Lean, read: Sequence[str]) -> dict[str, Any]:
    """Return each value of this file by its name, those of the lean variant `lean`.

    `read` are the names that whoever calls it reads of what it returns. It refuses a
    variant that is not there, and one that changes another value: it would change
    nothing, and the record of the pass would say it changed.
    """
    found = {
        name: value
        for name, value in globals().items()
        if name.isupper() and not name.startswith("_")
    }
    if not lean:
        return found
    if lean not in _LEANS:
        raise Refusal(f"{lean} does not exist")
    unread = [name for name in _LEANS[lean] if name not in read]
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
    return found | _LEANS[lean]
