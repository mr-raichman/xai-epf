"""The tests of the day counter of the date probe."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.models.lightgbm import date_probe
from xai_epf.parameters import DEVELOPMENT

_PERIOD = (DEVELOPMENT[1] - DEVELOPMENT[0]).days


@pytest.mark.operation(of=date_probe._with_counter)
@given(places=st.sets(st.integers(0, _PERIOD), min_size=1, max_size=5))
def test_the_counter_says_how_many_days_apart_two_rows_are(places: set[int]) -> None:
    """Two rows' counters differ by their days, 0 the period's first, all else kept."""
    import numpy as np
    import pandas as pd

    from tests.tables import numbered
    from xai_epf.inputs.columns import DAY_COUNTER

    held = np.repeat(sorted(places), 24)
    days = pd.Timestamp(DEVELOPMENT[0]) + pd.to_timedelta(held, unit="D")
    X = pd.DataFrame(numbered(len(held), 2), index=days, columns=["price", "hour"])
    found = date_probe._with_counter(X)
    assert found.columns.tolist() == [*X.columns, DAY_COUNTER]
    assert found[DAY_COUNTER].tolist() == held.tolist()
    assert found[X.columns].equals(X)
