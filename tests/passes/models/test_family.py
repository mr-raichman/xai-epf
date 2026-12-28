"""The tests of the rows a family is handed."""

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.models.family import Rows

_FIRST = pd.Timestamp("2019-01-01")
_DAYS = st.sets(st.integers(0, 9))


@pytest.mark.operation(of=Rows.on)
@given(held=_DAYS, asked=_DAYS, by_hour=st.booleans())
def test_the_rows_of_some_days_are_theirs_alone(
    held: set[int], asked: set[int], *, by_hour: bool
) -> None:
    """The rows of some days are all theirs and no other, each with what it predicts."""
    import numpy as np

    places = np.repeat(sorted(held), 24 if by_hour else 1).astype(int)
    index = _FIRST + pd.to_timedelta(places, unit="D")
    numbers = np.arange(len(places))
    rows = Rows(
        pd.DataFrame({"hour": numbers}, index=index), pd.Series(-numbers, index=index)
    )
    days = pd.DatetimeIndex([_FIRST + pd.Timedelta(days=day) for day in sorted(asked)])
    found = rows.on(days)
    kept = [number for number, place in enumerate(places) if place in asked]
    assert found.X["hour"].tolist() == kept
    assert np.array_equal(found.y, [-number for number in kept])
