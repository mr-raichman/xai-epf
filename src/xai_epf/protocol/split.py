"""How the weeks of the period are dealt, with the seed, as Trebbien et al. (2023) do.

Unlike in their article, the price of the day before is an input, and that is why the
training loses the days on each side of a held-out week.
"""

import datetime as dt
from collections.abc import Collection, Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

from xai_epf.inputs.days import DAYS_PER_WEEK
from xai_epf.parameters import DEVELOPMENT

# Why a day that lacks nothing is not dealt, as the records hold it: another of its week
# lacks something, or it is among the last ones, which make no whole week.
WEEK = "week"
NO_WHOLE_WEEK = "no_whole_week"


class Partition(NamedTuple):
    training: pd.DatetimeIndex
    validation: pd.DatetimeIndex
    test: pd.DatetimeIndex


def week_of(days: np.ndarray) -> np.ndarray:
    return (days - np.datetime64(DEVELOPMENT[0], "D")).astype(int) // DAYS_PER_WEEK


def deleted(
    lacking: Mapping[pd.Timestamp, list[str]],
) -> dict[dt.date, str | list[str]]:
    """Each day has its reason: the columns it lacks, by `lacking`, or `WEEK`.

    Or `NO_WHOLE_WEEK`, of the last days of the period.
    """
    days = pd.date_range(*DEVELOPMENT, freq="D")
    whole = len(days) - len(days) % DAYS_PER_WEEK
    weeks = [
        days[start : start + DAYS_PER_WEEK] for start in range(0, whole, DAYS_PER_WEEK)
    ]
    leaving = [week for week in weeks if not lacking.keys().isdisjoint(week)]
    return {day.date(): lacking.get(day, WEEK) for week in leaving for day in week} | {
        day.date(): NO_WHOLE_WEEK for day in days[whole:]
    }


def split(seed: int, deleted: Collection[dt.date], gap: int) -> Partition:
    """Each training day within `gap` days of a held-out one is left out of every part.

    A week with some day of `deleted` is not held out: the days beside it are dealt as
    any other.
    """
    days, dealt = _deal(seed, deleted)
    week = np.arange(len(days)) // DAYS_PER_WEEK
    training, validation, test = (np.isin(week, weeks) for weeks in dealt)
    held_out = validation | test
    beside = np.zeros(len(days), dtype=bool)
    for offset in range(1, gap + 1):
        beside[offset:] |= held_out[:-offset]
        beside[:-offset] |= held_out[offset:]
    return Partition(days[training & ~beside], days[validation], days[test])


def _deal(
    seed: int, deleted: Collection[dt.date]
) -> tuple[pd.DatetimeIndex, list[np.ndarray]]:
    """Return the days of the whole weeks, and the weeks of each part.

    The parts are in the order of `Partition`. A week with some day of `deleted` is of
    none. The shares of the validation and the test are rounded, and the training takes
    the rest.
    """
    from xai_epf.parameters import SHARES
    from xai_epf.seeds import seeded

    days = pd.date_range(*DEVELOPMENT, freq="D")
    weeks = len(days) // DAYS_PER_WEEK
    days = days[: weeks * DAYS_PER_WEEK]
    gone = days.isin(pd.to_datetime(list(deleted))).reshape(weeks, DAYS_PER_WEEK)
    kept = np.flatnonzero(~gone.any(axis=1))
    # Another label would deal the weeks otherwise.
    order = np.random.default_rng(seeded("split", seed)).permutation(kept)
    _, validation_share, test_share = SHARES
    validation = round(len(kept) * validation_share / 100)
    test = round(len(kept) * test_share / 100)
    ends = np.cumsum([len(kept) - validation - test, validation, test])
    return days, [
        order[start:end] for start, end in zip([0, *ends[:-1]], ends, strict=True)
    ]
