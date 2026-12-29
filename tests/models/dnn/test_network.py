"""The tests of what the neural network reads."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.tables import tables
from xai_epf.models.dnn import network


@pytest.mark.operation(of=network.inputs)
@given(weekdays=st.lists(st.integers(0, 6), min_size=3, max_size=3), other=tables(3, 2))
def test_the_network_reads_the_weekday_as_one_number(
    weekdays: list[int], other: np.ndarray
) -> None:
    """The network reads each day's weekday first, and every other column as it was."""
    import pandas as pd

    from xai_epf.inputs.columns import DAY_OF_WEEK, DAY_OF_WEEK_COLUMNS

    names = ["price_lag1_h00", "demand_fcst_h23"]
    dummies = pd.DataFrame(np.eye(7)[weekdays], columns=DAY_OF_WEEK_COLUMNS)
    # Between two others, so that no place says which columns are the dummies.
    held = pd.DataFrame(other, columns=names)
    found = network.inputs(
        pd.concat([held[names[:1]], dummies, held[names[1:]]], axis=1)
    )
    assert found.columns.tolist() == [DAY_OF_WEEK, *names]
    assert found[DAY_OF_WEEK].tolist() == weekdays
    assert np.array_equal(found[names], other)
