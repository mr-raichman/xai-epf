"""The tests of what tells two families apart."""

import math
import statistics

import numpy as np
import pytest

from tests.passes.measures.part_i.forecasts import by_day
from tests.passes.measures.told import value
from xai_epf.passes.measures.part_i import comparisons


@pytest.mark.formula(of=comparisons._diebold_mariano)
def test_the_p_value_of_diebold_and_mariano_is_of_one_tail() -> None:
    """The p-value is a normal's above the mean loss lost over its standard error."""
    # Losses 2, 4 and 6 against 1: they differ by 1, 3 and 5, of mean 3.
    day, hours = comparisons._diebold_mariano(by_day([2, -4, 6]), by_day([1, 1, -1]))
    variance = statistics.pvariance([1, 3, 5])
    # A normal is above z with probability erfc(z / √2) / 2.
    above = math.erfc(3 / math.sqrt(variance / 3) / math.sqrt(2)) / 2
    assert day == pytest.approx(above)
    assert hours == pytest.approx([above] * 24)


@pytest.mark.formula(of=comparisons._diebold_mariano)
def test_the_p_value_of_the_day_is_of_the_mean_loss_of_its_hours() -> None:
    """The test of the days is over each one's mean loss, and an hour's over its own."""
    # Half of the hours lose 2, 4 and 6 more, of mean 4, and half 0, 1 and 5, of mean 2:
    # the days, 1, 2.5 and 5.5, of mean 3.
    first = np.array([[2.0, 0.0] * 12, [4.0, 1.0] * 12, [6.0, 5.0] * 12])
    day, hours = comparisons._diebold_mariano(first, np.zeros((3, 24)))
    of_days = statistics.pvariance([1, 2.5, 5.5])
    assert day == pytest.approx(math.erfc(3 / math.sqrt(of_days / 3 * 2)) / 2)
    of_hour = statistics.pvariance([0, 1, 5])
    assert hours[23] == pytest.approx(math.erfc(2 / math.sqrt(of_hour / 3 * 2)) / 2)


@pytest.mark.formula(of=comparisons._diebold_mariano)
def test_families_that_predict_alike_have_no_p_value() -> None:
    """Two families whose losses never differ are not told apart, nor told equal."""
    # Each loses 2, 4 and 6: the differences are 0, with no variance to divide by.
    errors = by_day([2, -4, 6])
    day, hours = comparisons._diebold_mariano(errors, -errors)
    assert math.isnan(day)
    assert np.isnan(hours).all()


@pytest.mark.formula(of=comparisons._correlation_row)
def test_two_families_errors_correlate_by_the_mean_of_each_day() -> None:
    """The correlation of errors is Pearson's, of the mean error of each day."""
    from tests.passes.measures.part_i.forecasts import WAVE

    # The means of three days are 1, 2 and 6 against 2, 1 and 3, and the hours about
    # them alternate one way and the other.
    found = comparisons._correlation_row(
        "dnn", "lightgbm", 0, by_day([1, 2, 6]) + WAVE, by_day([2, 1, 3]) - WAVE
    )
    expected = statistics.correlation([1, 2, 6], [2, 1, 3])
    assert found["value"] == pytest.approx(expected)


def _errors(*maes: float) -> dict[int, np.ndarray]:
    """Return the errors of a family at each seed, of one day, of these MAE."""
    return {seed: by_day([mae]) for seed, mae in enumerate(maes)}


@pytest.mark.formula(of=comparisons._t_test_rows)
def test_the_corrected_t_widens_the_variance_by_the_weeks_shared() -> None:
    """The corrected t, and its posterior parted at 1 % of the mean MAE from 0."""
    # The MAE differ by 1, 2, 3 and 6, of mean 3, and there is a week tested for each 4
    # trained and validated on.
    rows = comparisons._t_test_rows(
        "dnn", "lightgbm", _errors(11, -12, 13, 16), _errors(10, 10, -10, 10), 1 / 4
    )
    variance = statistics.variance([1, 2, 3, 6])
    scale = math.sqrt((1 / 4 + 1 / 4) * variance)
    rope = 0.01 * (11 + 12 + 13 + 16 + 10 * 4) / 8
    # A t of 3 degrees is below t with probability
    # 1 / 2 + (x / (1 + x²) + arctan x) / π, x being t / √3.
    zero, left, right = ((edge - 3) / scale / 3**0.5 for edge in (0, -rope, rope))
    below = [
        1 / 2 + (x / (1 + x**2) + math.atan(x)) / math.pi for x in (zero, left, right)
    ]
    found = [
        value(rows, name)
        for name in ("t_statistic", "t_test", "t_left", "t_rope", "t_right")
    ]
    assert found == pytest.approx(
        [3 / scale, 2 * below[0], below[1], below[2] - below[1], 1 - below[2]]
    )


@pytest.mark.formula(of=comparisons._t_test_rows)
def test_differences_all_equal_have_no_t() -> None:
    """Two families as far apart at every seed have no dispersion, nor any t."""
    rows = comparisons._t_test_rows(
        "dnn", "lightgbm", _errors(3, 4, 5), _errors(1, 2, 3), 1 / 4
    )
    names = ("t_test", "t_statistic", "t_left", "t_rope", "t_right")
    assert all(math.isnan(value(rows, name)) for name in names)


@pytest.mark.formula(of=comparisons._t_test_rows)
def test_a_single_seed_has_no_t() -> None:
    """Two families with a single seed in common are not tested."""
    from tests.passes.measures.told import values

    rows = comparisons._t_test_rows("dnn", "lightgbm", _errors(3), _errors(1, 2), 1 / 4)
    assert values(rows, "t_test") == []


@pytest.mark.formula(of=comparisons._ratio)
def test_the_ratio_is_of_weeks_whatever_days_they_keep() -> None:
    """The ratio is the weeks tested over those trained and validated on, by weeks."""
    # From Tuesday 1 January: training keeps some days of the weeks 0, 1 and 4, the
    # validation the week 2 and the test the week 3.
    first = np.datetime64("2019-01-01")
    found = comparisons._ratio(
        first + np.arange(21, 28),
        first + np.array([0, 1, 5, 6, 7, 30]),
        first + np.arange(14, 21),
    )
    assert found == 1 / (3 + 1)
