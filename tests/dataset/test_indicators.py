"""The tests of an indicator read on the days of the dataset."""

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.dataset import indicators

_FIRST = pd.Timestamp("2019-01-01")
_SPAN = (3, 12)


@pytest.mark.operation(of=indicators._within)
@given(
    inside=st.sets(st.integers(*_SPAN), min_size=1),
    beside=st.sets(st.integers(0, 15)),
)
def test_an_indicator_keeps_the_days_of_the_dataset_as_they_were(
    inside: set[int], beside: set[int]
) -> None:
    """The days within the span stay, each with its values, and no other does."""
    from tests.tables import numbered

    places = sorted(inside | beside)
    frame = pd.DataFrame(
        numbered(len(places), 2),
        index=[_FIRST + pd.Timedelta(days=place) for place in places],
    )
    first, last = (_FIRST + pd.Timedelta(days=place) for place in _SPAN)
    found = indicators._within(frame, (first.date(), last.date()))
    kept = [_SPAN[0] <= place <= _SPAN[1] for place in places]
    assert found.equals(frame[kept])
