"""The tests of the plain values a record is written of."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.files import records

_LEAVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False),
    st.sampled_from(["", "price", "è"]),
    st.dates(),
)
_KEYS = st.one_of(st.integers(), st.dates(), st.sampled_from(["a", "b"]))
_VALUES = st.recursive(
    _LEAVES,
    lambda held: st.one_of(
        st.lists(held, max_size=3),
        st.lists(held, max_size=3).map(tuple),
        st.dictionaries(_KEYS, held, max_size=3),
    ),
    max_leaves=8,
)


@pytest.mark.operation(of=records.plain)
@given(value=_VALUES)
def test_a_plain_value_comes_back_from_its_file_as_it_went(value: object) -> None:
    """A plain value is the same once written as JSON and read."""
    import json

    plain = records.plain(value)
    assert json.loads(records.encoded(plain)) == plain
