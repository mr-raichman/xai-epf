"""The partition of Trebbien et al. (2023), by weeks shuffled with the seed.

The weeks of the period are split into training, validation and test. Unlike in their
article, the price of the day before is an input, and that is why the training loses the
day on each side of a held-out week; and a week with a day some input cannot fill is not
split.
"""

import collections

import numpy as np

from epf.parameters import SHARES
from epf.shared.calendar.days_per_week import DAYS_PER_WEEK

# The days of each part of a partition, in the order in which the weeks are split.
_Split = collections.namedtuple("_Split", "training validation test")


def _deal(seed, period, deleted, shares):
    """Return the days that are split and the weeks of each part, in seed order.

    The period is cut into weeks of seven days from the first, and the last days, which
    make no whole one, leave it, and every week with some day of `deleted`. The rest are
    shuffled with the seed and split in the order of `_Split`: to the validation and to
    the test, their share of `shares` rounded, and to the training, the rest.
    """
    import pandas as pd

    from epf.shared.seeded import seeded

    days = pd.date_range(*period, freq="D")
    weeks = len(days) // DAYS_PER_WEEK
    days = days[: weeks * DAYS_PER_WEEK]
    gone = days.isin(pd.to_datetime(list(deleted))).reshape(weeks, DAYS_PER_WEEK)
    kept = np.flatnonzero(~gone.any(axis=1))
    order = np.random.default_rng(seeded("split", seed)).permutation(kept)
    _, validation_share, test_share = shares
    validation = round(len(kept) * validation_share / 100)
    test = round(len(kept) * test_share / 100)
    ends = np.cumsum([len(kept) - validation - test, validation, test])
    return days, [
        order[start:end] for start, end in zip([0, *ends[:-1]], ends, strict=True)
    ]


def split(seed, period, deleted, gap, shares=SHARES):
    """Return the training, validation and test days of a seed.

    Every day that has a held-out day `gap` days away or fewer, on either side, leaves
    the training, and is of no part. A week with some day of `deleted` is not held out:
    the days beside it are split as any other.
    """
    days, dealt = _deal(seed, period, deleted, shares)
    part_of_week = np.full(len(days) // DAYS_PER_WEEK, -1)
    for part, weeks in enumerate(dealt):
        part_of_week[weeks] = part
    part_of_day = np.repeat(part_of_week, DAYS_PER_WEEK)

    training = part_of_day == 0
    held_out = (part_of_day == 1) | (part_of_day == 2)
    beside = np.zeros(len(days), dtype=bool)
    for offset in range(1, gap + 1):
        beside[offset:] |= held_out[:-offset]
        beside[:-offset] |= held_out[offset:]
    return _Split(
        days[training & ~beside], days[part_of_day == 1], days[part_of_day == 2]
    )
