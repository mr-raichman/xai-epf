"""The tests of the penalties the elastic net is searched on."""

import pytest

from xai_epf.passes.models.elastic_net import search


@pytest.mark.formula(of=search._penalty)
def test_the_penalties_go_down_by_one_ratio_to_the_smallest() -> None:
    """Each penalty is the one before by one ratio, the last 1e-4 of the first."""
    import numpy as np

    from tests.passes.models.elastic_net.hours import hour

    # The largest is 3 / 0.5: of a column 1 and -1, and a target 3 and -3.
    hours = (hour(np.array([[1.0], [-1.0]]), np.array([3.0, -3.0])),)
    found = [search._penalty(hours, 0.5, step) for step in (0, 7, 49)]
    largest = (1 * 3 + -1 * -3) / (2 * 0.5)
    assert found == pytest.approx([largest, largest * 1e-4 ** (7 / 49), largest * 1e-4])
