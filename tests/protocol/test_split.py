"""The tests of how the weeks of the period are dealt."""

import datetime as dt
from collections.abc import Generator
from contextlib import contextmanager

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.inputs.days import DAYS_PER_WEEK
from xai_epf.parameters import DEVELOPMENT
from xai_epf.protocol import split

_FIRST = DEVELOPMENT[0]
# The days of a period, by its length: of whole weeks and of others.
_LENGTHS = st.integers(1, 300)
_SEEDS = st.integers(0, 1000)
# Days that leave the period, by their place in it, those past its end none.
_GONE = st.sets(st.integers(0, 299), max_size=12)


@contextmanager
def _period(length: int) -> Generator[list[dt.date]]:
    """Have the period last `length` days, and hand them."""
    from unittest import mock

    days = [_FIRST + dt.timedelta(days=place) for place in range(length)]
    with mock.patch.object(split, "DEVELOPMENT", (days[0], days[-1])):
        yield days


def _split(
    length: int, gone: set[int], seed: int, gap: int
) -> tuple[list[int], list[int], list[int]]:
    """Return the places in the period of the days of each part."""
    with _period(length) as days:
        deleted = [days[place] for place in gone if place < length]
        parts = split.split(seed, deleted, gap)
    training, validation, test = (
        [(day.date() - _FIRST).days for day in part] for part in parts
    )
    return training, validation, test


def _dealt(length: int, gone: set[int]) -> set[int]:
    """Return the places of the days of the whole weeks that lack none."""
    return {
        place
        for week in range(length // DAYS_PER_WEEK)
        for days in [range(week * DAYS_PER_WEEK, (week + 1) * DAYS_PER_WEEK)]
        if gone.isdisjoint(days)
        for place in days
    }


def _weeks(places: list[int]) -> set[int]:
    return {place // DAYS_PER_WEEK for place in places}


def _of(places: list[int], weeks: set[int]) -> list[int]:
    return [place for place in places if place // DAYS_PER_WEEK in weeks]


@pytest.mark.operation(of=split.split)
@given(length=_LENGTHS, gone=_GONE, seed=_SEEDS, gap=st.integers(0, 9))
def test_whole_weeks_are_held_out_in_their_shares(
    length: int, gone: set[int], seed: int, gap: int
) -> None:
    """Validation and test have whole weeks of their own, to half a week their share."""
    _, validation, test = _split(length, gone, seed, gap)
    dealt = sorted(_dealt(length, gone))
    assert set(validation).isdisjoint(test)
    for part, share in ((validation, 0.32), (test, 0.2)):
        weeks = _weeks(part)
        assert part == _of(dealt, weeks)
        assert abs(len(weeks) - share * len(_weeks(dealt))) <= 0.5 + 1e-9


@pytest.mark.operation(of=split.split)
@given(length=_LENGTHS, gone=_GONE, seed=_SEEDS, gap=st.integers(0, 9))
def test_a_day_trains_where_no_held_out_day_is_within_the_gap(
    length: int, gone: set[int], seed: int, gap: int
) -> None:
    """A day dealt trains exactly where every held-out one is farther than the gap."""
    training, validation, test = _split(length, gone, seed, gap)
    held_out = {*validation, *test}
    assert training == [
        place
        for place in sorted(_dealt(length, gone))
        if held_out.isdisjoint(range(place - gap, place + gap + 1))
    ]


@pytest.mark.operation(of=split.deleted)
@given(
    length=_LENGTHS,
    lacking=st.dictionaries(
        st.integers(0, 299), st.just(["price_lag1", "hydro_sched_lag1"]), max_size=12
    ),
)
def test_a_day_leaves_with_its_week_and_past_the_last_whole_one(
    length: int, lacking: dict[int, list[str]]
) -> None:
    """A day leaves the period exactly where its week lacks a day or is not whole."""
    import pandas as pd

    with _period(length) as days:
        gone = split.deleted(
            {
                pd.Timestamp(days[place]): why
                for place, why in lacking.items()
                if place < length
            }
        )
    dealt = _dealt(length, {place for place in lacking if place < length})
    assert list(gone) == [day for place, day in enumerate(days) if place not in dealt]
    for day, why in gone.items():
        place = (day - _FIRST).days
        whole = place < length - length % DAYS_PER_WEEK
        without = split.WEEK if whole else split.NO_WHOLE_WEEK
        assert why == (lacking.get(place, without) if whole else without)
