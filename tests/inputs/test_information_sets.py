"""The tests of an information set resolved."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.inputs import information, information_sets

_LAGS = st.lists(st.integers(1, 9), min_size=1, max_size=3, unique=True)
_SERIES = st.fixed_dictionaries(
    {"demand_fcst": _LAGS}, optional={information.PRICE: _LAGS}
)


@pytest.mark.operation(of=information_sets._resolved)
@given(series=_SERIES, reference=st.booleans())
def test_the_gap_reaches_every_lag_the_price_is_read_at(
    series: dict[str, list[int]], *, reference: bool
) -> None:
    """The gap is the farthest day a price is read of, the reference's among them."""
    found = information_sets._resolved("SOME", series, weighed=reference)
    read = series.get(information.PRICE, [])
    if reference:
        read = [*read, information.REFERENCE_LAG]
    assert all(lag <= found.gap for lag in read)
    assert found.gap in (read or [0])
