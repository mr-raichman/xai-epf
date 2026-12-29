"""The tests of the dataset's file."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.dataset import stored
from xai_epf.inputs.days import HOURS_PER_DAY

_FIRST = pd.Timestamp("2019-12-30")
_CELLS = st.one_of(st.floats(-1e6, 1e6), st.just(float("nan")), st.just(0.1 + 0.2))


@st.composite
def _series(draw: st.DrawFn) -> pd.DataFrame:
    """Draw a series of its own stretch of days."""
    from xai_epf.inputs.days import HOUR_COLUMNS

    start, count = draw(st.integers(0, 3)), draw(st.integers(1, 2))
    cells = HOURS_PER_DAY * count
    values = draw(st.lists(_CELLS, min_size=cells, max_size=cells))
    return pd.DataFrame(
        np.array(values).reshape(count, HOURS_PER_DAY),
        index=pd.date_range(_FIRST + pd.Timedelta(days=start), periods=count),
        columns=HOUR_COLUMNS,
    )


@pytest.mark.operation(of=stored.table)
@given(one=_series(), other=_series())
def test_the_file_gives_back_each_series_to_the_last_digit(
    one: pd.DataFrame, other: pd.DataFrame
) -> None:
    """Each value is read back whole at its day and hour, and empty where none was."""
    found = {"price": one, "demand_fcst": other}
    table = stored.table(stored.content(found))
    first = min(one.index[0], other.index[0])
    last = max(one.index[-1], other.index[-1])
    assert list(table.index) == [
        (f"{day:%Y-%m-%d}", hour)
        for day in pd.date_range(first, last)
        for hour in range(HOURS_PER_DAY)
    ]
    for name, frame in found.items():
        expected = frame.reindex(pd.date_range(first, last)).to_numpy().ravel()
        assert np.array_equal(table[name].to_numpy(), expected, equal_nan=True)
