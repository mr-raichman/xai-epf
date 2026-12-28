"""The tests of the seed each random choice takes."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf import seeds

# A label and the numbers of its choice, one that ends in zeros among them.
_LISTS = st.tuples(
    st.sampled_from(["fit", "split"]),
    st.lists(st.one_of(st.integers(0, 20), st.sampled_from(["", "0", "dnn"]))),
)


@pytest.mark.operation(of=seeds.seeded)
@given(one=_LISTS, other=_LISTS)
def test_two_choices_take_two_seeds_of_32_bits(
    one: tuple[str, list[str | int]], other: tuple[str, list[str | int]]
) -> None:
    """Two choices have one seed only where they are the same, each of 32 bits."""
    found = [seeds.seeded(label, *parts) for label, parts in (one, other)]
    assert (found[0] == found[1]) == (one == other)
    assert all(0 <= seed < 2**32 for seed in found)
