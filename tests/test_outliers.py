import numpy as np

from xai_epf.build.outliers import _hampel_score


def test_a_window_without_spread_scores_zero():
    # Shape of the hours at 0.00 of 2014, with a different value in the middle.
    values = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0]
    score = _hampel_score(values, 3)
    assert np.isnan(score[:3]).all() and np.isnan(score[4:]).all()
    assert score[3] == 0.0


def test_the_score_is_aligned_with_the_centre_of_its_window():
    values = [1.0, 2.0, 3.0, 40.0, 5.0, 6.0, 7.0, 8.0]
    score = _hampel_score(values, 1)
    assert np.nanargmax(score) == 3
