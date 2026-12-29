"""The tests of the names of the columns and of their groups."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.inputs import columns

# Names that begin one with another, as a series' does with that of its next lag.
_NAMES = ("price", "price_spread", "demand_fcst", "demand_fcst_lag1x")

_LAGS = st.lists(st.sampled_from([0, 1, 2, 12]), min_size=1, unique=True)


@pytest.mark.operation(of=columns.groups)
@given(
    series=st.dictionaries(st.sampled_from(_NAMES), _LAGS, min_size=1),
    whole=st.booleans(),
)
def test_a_column_is_of_the_series_it_was_named_by(
    series: dict[str, list[int]], *, whole: bool
) -> None:
    """A column named by a series at a lag is of that group and of no other's."""
    built = {
        name: group
        for one, lags in series.items()
        for group in [columns.column(one, lag) for lag in lags]
        for name in (columns.hour_columns(group) if whole else [group])
    } | {
        columns.DAY_COUNTER: columns.DATE,
        columns.HOUR: columns.CALENDAR,
        **dict.fromkeys(columns.DAY_OF_WEEK_COLUMNS, columns.CALENDAR),
        "price_lag1_h24": columns.CALENDAR,
    }
    assert columns.groups(built, series).tolist() == list(built.values())
