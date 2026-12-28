"""The tests of how far a value lies from its neighbours."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.dataset import outliers
from xai_epf.dataset.parameters import HIGHEST

# Fewer scores than are kept, and more, of few levels so that some tie.
_LEVELS = st.integers(0, 50)
_SCORES = st.one_of(
    st.lists(_LEVELS, min_size=1, max_size=5),
    st.lists(_LEVELS, min_size=HIGHEST, max_size=HIGHEST + 20),
)


def _scores(values: list[float], half_width: int) -> np.ndarray:
    median, mad = outliers._window_median_mad(np.array(values), half_width)
    return outliers._hampel_score(np.array(values), median, mad)


@pytest.mark.formula(of=outliers._hampel_score)
def test_a_value_is_scored_by_the_mads_to_its_window_s_median() -> None:
    """A value's score is its distance to its window's median, in MADs of the window."""
    # The window of 40 is 3, 40 and 5: of median 5, and distances to it 2, 35 and 0.
    scores = _scores([1.0, 2.0, 3.0, 40.0, 5.0, 6.0, 7.0], 1)
    assert scores[3] == (40 - 5) / (5 - 3)


@pytest.mark.formula(of=outliers._hampel_score)
def test_a_window_without_a_mad_scores_zero() -> None:
    """A value scores 0 where over half of its window is the same."""
    assert _scores([0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0], 3)[3] == 0.0


@pytest.mark.formula(of=outliers._hampel_score)
def test_a_value_without_a_whole_window_has_no_score() -> None:
    """The first and the last values, whose window is not whole, have no score."""
    scores = _scores([1.0, 2.0, 4.0, 8.0], 1)
    assert math.isnan(scores[0])
    assert math.isnan(scores[-1])


@pytest.mark.operation(of=outliers.highest)
@given(scores=_SCORES)
def test_no_score_left_out_is_above_one_kept(scores: list[int]) -> None:
    """The scores kept go from low to high, and none left out is above any of them."""
    flat = np.array(scores, dtype=float)
    kept = outliers.highest(flat)
    assert len(set(kept)) == len(kept) == min(HIGHEST, len(flat))
    assert np.all(np.diff(flat[kept]) >= 0)
    assert np.all(np.delete(flat, kept) <= flat[kept[0]])


@pytest.mark.operation(of=outliers.highest)
@given(scores=st.lists(_LEVELS, max_size=5), absent=st.integers(1, 5))
def test_no_value_without_a_score_is_kept(scores: list[int], absent: int) -> None:
    """A value without a score is never among the highest."""
    flat = np.array([*scores, *[math.nan] * absent], dtype=float)
    assert not np.isnan(flat[outliers.highest(flat)]).any()
