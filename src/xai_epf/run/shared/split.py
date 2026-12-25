"""The partition of Trebbien et al. (2023), by weeks shuffled with the seed.

The weeks of the period are split into training, validation and test. Unlike in their
article, the price of the day before is an input, and that is why the training loses the
day on each side of a held-out week; and a week with a day some input cannot fill is not
split.
"""

import datetime as dt
from collections.abc import Collection
from typing import NamedTuple

import numpy as np
import pandas as pd

from xai_epf.parameters import SHARES
from xai_epf.shared.calendar.days_per_week import DAYS_PER_WEEK


class Partition(NamedTuple):
    """The days of each part of a partition, in the order in which weeks are split."""

    training: pd.DatetimeIndex
    validation: pd.DatetimeIndex
    test: pd.DatetimeIndex


def _deal(
    seed: int,
    period: tuple[dt.date, dt.date],
    deleted: Collection[dt.date],
    shares: tuple[int, int, int],
) -> tuple[pd.DatetimeIndex, list[np.ndarray]]:
    """Return the days that are split and the weeks of each part, in seed order.

    The period is cut into weeks of seven days from the first, and the last days, which
    make no whole one, leave it, and every week with some day of `deleted`. The rest are
    shuffled with the seed and split in the order of `Partition`: to the validation and
    to the test, their share of `shares` rounded, and to the training, the rest.
    """
    from xai_epf.shared.seeded import seeded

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


def split(
    seed: int,
    period: tuple[dt.date, dt.date],
    deleted: Collection[dt.date],
    gap: int,
    shares: tuple[int, int, int] = SHARES,
) -> Partition:
    """Return the training, validation and test days of a seed.

    Every day that has a held-out day `gap` days away or fewer, on either side, leaves
    the training, and is of no part. A week with some day of `deleted` is not held out:
    the days beside it are split as any other.
    """
    days, dealt = _deal(seed, period, deleted, shares)
    week = np.arange(len(days)) // DAYS_PER_WEEK
    training, validation, test = (np.isin(week, weeks) for weeks in dealt)
    held_out = validation | test
    beside = np.zeros(len(days), dtype=bool)
    for offset in range(1, gap + 1):
        beside[offset:] |= held_out[:-offset]
        beside[:-offset] |= held_out[offset:]
    return Partition(days[training & ~beside], days[validation], days[test])
