"""The values chosen for the whole project, and the trial variants that replace some.

They are a measurement's, and a trial pass changes those of its variant. Each is a name
of this module in capitals with no underscore before it, which is how `chosen` finds
them all for a pass to save in each family's record.
"""

import datetime

from epf import Refusal

### Period and partition ###

# The period that is described, from the first day of the D+1 forecasts to the last
# Monday of the downloaded data, in weeks from Tuesday to Monday. Every choice is made
# within it.
DEVELOPMENT = (datetime.date(2019, 1, 1), datetime.date(2026, 9, 28))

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
# of the tree and of the elastic net and 100 of the network; a number, that of a smoke,
# limits them all.
TRIALS = None

# The best different configurations of each seed that are explained: Trebbien et al.
# (2023) keep the ten best.
BEST = 10


### Explanation ###

# Test days of each seed that are explained, counted from the first. `None` means all
# of them, the whole protocol.
EXPLAINED_DAYS = None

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


### Smoke ###

# What a trial pass puts in place of the measurement's values, and nothing more, in
# variants: each dictionary named `_SMOKE`, or `_SMOKE_` and a number, and listed in
# `_SMOKES` by its name without the underscore, is chosen by the option `--smoke`, or
# `--smoke 1` with its number. The seeds of each are among those that make the neural
# network's first trials cheap, as long as they do not change its space or the sampler's
# seed, and the three sets share none, because a pass extends any trial study it finds.

# The fastest, to compare two passes byte by byte and see that the code does not fail:
# two seeds of two configurations, the least that makes each number between seeds and
# within one.
_SMOKE = {"SEEDS": (3, 11), "TRIALS": 2, "EXPLAINED_DAYS": 7}
# Enough to judge whether a figure is worth it.
_SMOKE_1 = {"SEEDS": (2, 16, 18), "TRIALS": 6, "BEST": 3, "EXPLAINED_DAYS": 30}
# Enough to see the direction and the evident relations, without being a measurement.
_SMOKE_2 = {"SEEDS": (1, 4, 17), "TRIALS": 20, "BEST": 5}

# Each variant by its name, the one `--smoke` chooses.
_SMOKES = {"SMOKE": _SMOKE, "SMOKE_1": _SMOKE_1, "SMOKE_2": _SMOKE_2}


def flag(variant):
    """Return what is typed to choose a trial variant: `--smoke 1` for `SMOKE_1`."""
    return f"--smoke {variant.removeprefix('SMOKE').removeprefix('_')}".strip()


def variant(number=""):
    """Return the name of the trial variant a number chooses, `SMOKE` with none.

    Refuse what is not a number.
    """
    if not number:
        return "SMOKE"
    if not number.isdigit():
        raise Refusal(f"a trial variant is chosen by its number, and {number} is none")
    return f"SMOKE_{number}"


def chosen(smoke, read):
    """Return each value of this file by its name, those of the smoke variant `smoke`.

    `smoke` is the name of a variant, `SMOKE_1`, or false for a measurement, and `read`
    the names that whoever calls it reads of what it returns. It refuses a variant that
    is not there, and one that changes another value: it would change nothing, and the
    record of the pass would say it changed.
    """
    found = {
        name: value
        for name, value in globals().items()
        if name.isupper() and not name.startswith("_")
    }
    if not smoke:
        return found
    if smoke not in _SMOKES:
        raise Refusal(f"{smoke} does not exist")
    unread = [name for name in _SMOKES[smoke] if name not in read]
    if unread:
        changed = (
            f"{unread[0]}, which no command reads from a variant"
            if len(unread) == 1
            else f"{len(unread)} values no command reads from a variant, the first "
            f"{unread[0]}"
        )
        raise Refusal(
            f"{smoke} changes {changed}; those read from one: {', '.join(read)}"
        )
    return found | _SMOKES[smoke]
