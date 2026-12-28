"""The tests of the transformation of what the elastic net reads and predicts."""

import math
import statistics

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.models.elastic_net.scaling import Scaler


def _scaler(values: np.ndarray) -> Scaler:
    names = [f"column_{number}" for number in range(values.shape[1])]
    return Scaler(values, names, std_where_flat=True)


@st.composite
def _moving(draw: st.DrawFn) -> np.ndarray:
    """Draw some columns, none of them of one value alone."""
    from tests.tables import CELLS

    rows = draw(st.integers(2, 6))
    column = st.lists(CELLS, min_size=rows, max_size=rows).filter(
        lambda values: len(set(values)) > 1
    )
    drawn = draw(st.lists(column, min_size=1, max_size=3))
    return np.array(drawn, dtype=float).T


@pytest.mark.formula(of=Scaler.forward)
def test_a_value_is_the_asinh_of_its_distance_to_the_median_in_mads() -> None:
    """A value is told by the asinh of its distance to the median, in normal MADs."""
    # The median is 2, and the median of the distances to it, 2, 1, 0, 1 and 8, is 1.
    fitting = np.array([[0.0], [1.0], [2.0], [3.0], [10.0]])
    scaler = Scaler(fitting, ["price"], std_where_flat=False)
    # The MAD of a normal of deviation 1 is its third quartile.
    deviation = 1 / statistics.NormalDist().inv_cdf(3 / 4)
    found = scaler.forward(np.array([[7.0], [-1.0]]))
    assert found.ravel().tolist() == pytest.approx(
        [math.asinh((7 - 2) / deviation), math.asinh((-1 - 2) / deviation)]
    )


@pytest.mark.formula(of=Scaler.forward)
def test_a_column_without_a_mad_is_scaled_by_its_deviation() -> None:
    """A column with no MAD is scaled by its standard deviation, over all its rows."""
    # The median and the MAD are 0.
    fitting = np.array([[0.0], [0.0], [0.0], [0.0], [10.0]])
    found = _scaler(fitting).forward(np.array([[6.0]]))
    deviation = statistics.pstdev([0, 0, 0, 0, 10])
    assert found.item() == pytest.approx(math.asinh((6 - 0) / deviation))


@pytest.mark.operation(of=Scaler.back)
@given(values=_moving())
def test_a_value_comes_back_from_its_transformation(values: np.ndarray) -> None:
    """What is transformed comes back to what it was."""
    scaler = _scaler(values)
    back = scaler.back(scaler.forward(values))
    assert back == pytest.approx(values, rel=1e-9, abs=1e-9)


@pytest.mark.operation(of=Scaler.forward)
@given(values=_moving())
def test_a_column_is_scaled_by_itself_alone(values: np.ndarray) -> None:
    """A column is transformed the same whatever columns stand beside it."""
    together = _scaler(values).forward(values)
    for number in range(values.shape[1]):
        alone = values[:, [number]]
        assert np.array_equal(together[:, [number]], _scaler(alone).forward(alone))
