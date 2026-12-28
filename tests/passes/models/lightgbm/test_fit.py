"""The tests of the rows the tree's interactions are explained of."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.parameters import INTERACTION_ROWS
from xai_epf.passes.models.lightgbm import fit


@pytest.mark.operation(of=fit._sample)
@given(count=st.integers(1, 3 * INTERACTION_ROWS), seed=st.integers(0, 100))
def test_the_sample_is_of_rows_explained_each_once(count: int, seed: int) -> None:
    """The sample is of different rows of those explained, in order, all if few."""
    found = fit._sample(count, seed).tolist()
    assert found == sorted(set(found))
    assert len(found) == min(count, INTERACTION_ROWS)
    assert 0 <= found[0] <= found[-1] < count
