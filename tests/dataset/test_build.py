"""The tests of a series made of its indicators."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.dataset import build

_FIRST = pd.Timestamp("2019-01-01")
# The days an indicator has, by their place from the first.
_THERE = st.sets(st.integers(0, 9), min_size=1)


def _day(place: int) -> pd.Timestamp:
    return _FIRST + pd.Timedelta(days=place)


def _part(number: int, places: set[int]) -> pd.DataFrame:
    """Return an indicator of the days at `places`, whose every value differs."""
    from tests.tables import numbered

    return pd.DataFrame(
        numbered(len(places), 2, 1000 * number),
        index=[_day(place) for place in sorted(places)],
    )


def _summed(parts: list[pd.DataFrame], day: pd.Timestamp) -> np.ndarray:
    """Return the sum of the indicators on a day, empty where one of them lacks it."""
    return sum((part.reindex([day]).to_numpy()[0] for part in parts), np.zeros(2))


@pytest.mark.operation(of=build._summed)
@given(there=st.lists(_THERE, min_size=1, max_size=3))
def test_a_series_is_the_sum_of_its_indicators_day_by_day(
    there: list[set[int]],
) -> None:
    """Each day of a series is the sum of its indicators, empty where one lacks it."""
    parts = [_part(number, places) for number, places in enumerate(there)]
    found = build._summed(parts)
    days = {day for part in parts for day in part.index}
    assert list(found.index) == list(pd.date_range(min(days), max(days)))
    for day, row in zip(found.index, found.to_numpy(), strict=True):
        assert np.array_equal(row, _summed(parts, day), equal_nan=True)
