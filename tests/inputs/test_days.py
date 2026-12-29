"""The tests of the table of a local day."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.inputs import days

_OFFSETS = st.sets(st.integers(0, 20), min_size=1)


@pytest.mark.operation(of=days.lagged)
@given(there=_OFFSETS, asked=_OFFSETS, lag=st.integers(0, 8))
def test_a_day_reads_the_row_of_its_lag(
    there: set[int], asked: set[int], lag: int
) -> None:
    """A day reads the row of as many days before as the lag, empty if it is absent."""
    import numpy as np
    import pandas as pd

    from tests.tables import numbered

    first = pd.Timestamp("2019-02-20")
    held = first + pd.to_timedelta(sorted(there), unit="D")
    frame = pd.DataFrame(numbered(len(held), 2), index=held)
    wanted = first + pd.to_timedelta(sorted(asked), unit="D")
    found = days.lagged(frame, lag, wanted)
    assert found.index.equals(wanted)
    for offset, row in zip(sorted(asked), found.to_numpy(), strict=True):
        if offset - lag in there:
            before = first + pd.Timedelta(days=offset - lag)
            assert np.array_equal(row, frame.loc[before])
        else:
            assert np.isnan(row).all()
