"""The tests of the metrics of a forecast at one seed."""

import math
import statistics

import numpy as np
import pytest
from numpy.typing import ArrayLike

from tests.passes.measures.part_i.forecasts import at_hours, by_day, forecast, rising
from tests.passes.measures.told import value
from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.measures.part_i import seed

# Days from a Tuesday, the first of each week the partition deals.
_DAYS = np.datetime64("2019-01-01") + np.arange(24)


def _metric(
    name: str,
    actual: np.ndarray,
    error: ArrayLike,
    copies: dict[str, Forecast] | None = None,
    copy: str | None = None,
) -> float:
    """Return a metric of a forecast of the first days, over a copy where said."""
    made = forecast(_DAYS[: len(actual)], actual, error)
    rows = seed.whole("dnn", 3, made, copies or {})
    return value(rows, name, other_family=copy)


def _of_means(name: str, means: list[float], error: ArrayLike) -> float:
    """Return a metric of a forecast of the first days, of these mean prices."""
    return _metric(name, rising(means), error)


def _of_fortnight(name: str) -> float:
    """Return a metric of a week at 10 on average and one at 20.

    The errors are 1 in the first and -4 in the second.
    """
    error = by_day([1.0] * 7 + [-4.0] * 7)
    return _of_means(name, [10.0] * 7 + [20.0] * 7, error)


@pytest.mark.formula(of=seed.whole)
def test_the_mse_and_its_root_are_of_every_row() -> None:
    """The MSE is the mean squared error of the rows, and the RMSE its root."""
    assert _of_fortnight("mse") == pytest.approx((1**2 + 4**2) / 2)
    assert _of_fortnight("rmse") == pytest.approx(math.sqrt((1**2 + 4**2) / 2))


@pytest.mark.formula(of=seed.whole)
def test_the_mdae_is_the_median_of_the_absolute_errors() -> None:
    """The MdAE is the median of the errors without their sign, not their mean."""
    # A day of 20 hours that err by 1, two by 9 and two by -9.
    error = at_hours(1.0, h00=9.0, h01=9.0, h02=-9.0, h03=-9.0)
    assert _of_means("mdae", [50], error) == pytest.approx((1 + 1) / 2)


@pytest.mark.formula(of=seed.whole)
def test_the_mean_error_is_the_price_less_the_forecast() -> None:
    """The mean error keeps its sign, positive where the forecast falls short."""
    assert _of_fortnight("mean_error") == pytest.approx((1 - 4) / 2)


@pytest.mark.formula(of=seed.whole)
def test_the_wape_is_the_errors_over_the_prices() -> None:
    """The WAPE is the sum of the absolute errors over that of the absolute prices."""
    assert _of_fortnight("wape") == pytest.approx((1 + 4) / (10 + 20))


@pytest.mark.formula(of=seed.whole)
def test_the_wape_takes_a_negative_price_without_its_sign() -> None:
    """A price below zero adds to what the WAPE divides by."""
    price = at_hours(10.0, h00=-10.0, h01=-10.0)
    assert _metric("wape", price, rising([3.0])) == pytest.approx(3 / 10)


@pytest.mark.formula(of=seed.whole)
def test_the_wmae_is_the_mean_of_each_week_s_mae_over_its_price() -> None:
    """The WMAE averages, over the weeks dealt, the MAE of each over its mean price."""
    assert _of_fortnight("wmae") == pytest.approx((1 / 10 + 4 / 20) / 2)


@pytest.mark.formula(of=seed.whole)
def test_the_correlation_is_pearson_s_of_every_row() -> None:
    """The correlation of the forecast is Pearson's over all the rows together."""
    from tests.passes.measures.part_i.forecasts import WAVE

    # The price of both days is 1 above 5 half of the hours and 1 below the other; the
    # forecast, 3 times as far the first day, and as far the second, right 12 hours.
    halves = WAVE * ([1] * 12 + [-1] * 12)
    actual, predicted = 5 + np.stack([WAVE, WAVE]), np.stack([3 * WAVE, halves])
    products = 24 * 3 + 12 - 12
    assert _metric("corr", actual, actual - predicted) == pytest.approx(
        products / math.sqrt((24 + 24) * (24 * 3**2 + 24))
    )


@pytest.mark.formula(of=seed.whole)
def test_the_cov_e_is_the_logarithm_of_the_errors_determinant() -> None:
    """The Cov-e is the log-determinant of the mean products of the hours' errors."""
    # 24 days, that of the place h erring by 2 at the hour h and by 1 at the next: a
    # triangular matrix, whose determinant is the product of its diagonal.
    error = np.diag([2.0] * 24) + np.diag([1.0] * 23, k=1)
    found = _of_means("cov_e", [50.0] * 24, error)
    assert found == pytest.approx(24 * math.log(2**2 / 24))


@pytest.mark.formula(of=seed.whole)
def test_errors_without_a_determinant_have_no_cov_e() -> None:
    """The Cov-e is not a number where the determinant of the errors is not positive."""
    assert math.isnan(_of_means("cov_e", [50], 0.0))


@pytest.mark.formula(of=seed._spearman_by_day)
def test_the_correlation_of_a_day_is_of_the_ranks_of_its_hours() -> None:
    """A day's correlation is that of its hours' ranks, tied ones at their mean."""
    actual = np.array([[1.0, 2.0, 3.0, 40.0], [0.0, 0.0, 5.0, 9.0]])
    predicted = np.array([[1.0, 3.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
    # The first day's ranks differ by 1 at two hours. The second's are 1.5, 1.5, 3 and
    # 4, against 1, 2, 3 and 4.
    tied = statistics.correlation([1.5, 1.5, 3, 4], [1, 2, 3, 4])
    assert seed._spearman_by_day(actual, predicted) == pytest.approx(
        [1 - 6 * (1 + 1) / (4 * (4**2 - 1)), tied]
    )


@pytest.mark.formula(of=seed.whole)
def test_the_corr_f_is_the_mean_of_the_days_correlations() -> None:
    """The Corr-f averages the correlation of each day's ranks."""
    # Two days in the order of the price and one in the opposite.
    actual = rising([10.0, 200.0, 50.0])
    predicted = actual * np.array([[1.0], [1.0], [-1.0]])
    found = _metric("corr_f", actual, actual - predicted)
    assert found == pytest.approx((1 + 1 - 1) / 3)


def _of_extremes(name: str) -> float:
    """Return a metric of two days whose lowest price lasts from 10 to 15.

    They are at 50 but there, at 0, and at 20, at 100. The first forecast is lowest at
    14 and highest at 19; the second, lowest at 3 and at 12 alike, and highest at 20.
    """
    lowest = {f"h{hour}": 0.0 for hour in range(10, 16)}
    actual = np.repeat(at_hours(50.0, h20=100.0, **lowest), 2, axis=0)
    predicted = np.concatenate(
        [at_hours(40.0, h14=1.0, h19=90.0), at_hours(40.0, h03=2.0, h12=2.0, h20=95.0)]
    )
    return _metric(name, actual, actual - predicted)


@pytest.mark.formula(of=seed.whole)
def test_the_mhd_is_the_hours_to_the_nearest_extreme() -> None:
    """The MHD is, a day, the hours from each extreme forecast to the nearest true."""
    assert _of_extremes("mhd") == (14 - 14 + 20 - 19 + 10 - 3 + 20 - 20) / 2


@pytest.mark.formula(of=seed.whole)
def test_the_mpd_is_the_price_lost_at_the_extremes_forecast() -> None:
    """The MPD is, a day, the price from each extreme to that of the hour forecast."""
    assert _of_extremes("mpd") == (0 - 0 + 100 - 50 + 50 - 0 + 100 - 100) / 2


@pytest.mark.formula(of=seed.whole)
def test_the_rmae_over_a_copy_is_the_mae_over_its_own() -> None:
    """The rMAE over a secondary copy divides by the MAE of that copy."""
    day, price = ["2019-01-01"], rising([50])
    copies = {
        "naive_similar_day": forecast(day, price, -4.0),
        "naive_previous_day": forecast(day, price, 8.0),
    }
    found = [_metric("rmae", price, 1.0, copies, name) for name in copies]
    assert found == pytest.approx([1 / 4, 1 / 8])


def _scaled(name: str) -> float:
    """Return a metric of errors of 1 and of -3 over a copy's in training.

    That has an MAE of 4 and an MSE of 25.
    """
    error = by_day([1.0, -3.0])
    return value(seed.scaled("dnn", 0, error, "naive_previous_week", 4.0, 25.0), name)


@pytest.mark.formula(of=seed.scaled)
def test_the_mase_is_the_mae_over_the_copy_s_in_training() -> None:
    """The MASE divides the MAE by that of the copy on the training days."""
    assert _scaled("mase") == pytest.approx(((1 + 3) / 2) / 4)


@pytest.mark.formula(of=seed.scaled)
def test_the_rmsse_is_the_root_of_the_mse_over_the_copy_s_in_training() -> None:
    """The RMSSE is the root of the MSE over that of the copy on the training days."""
    expected = math.sqrt(((1**2 + 3**2) / 2) / 25)
    assert _scaled("rmsse") == pytest.approx(expected)


@pytest.mark.formula(of=seed.by_hour)
def test_the_metrics_of_an_hour_are_of_its_rows_alone() -> None:
    """The MAE and the R² of an hour are over the days at that hour alone."""
    # At 5 the price is 20 and 30, and the errors 1 and -3; at the others, 100.
    actual = np.concatenate([at_hours(7.0, h05=20.0), at_hours(9.0, h05=30.0)])
    error = np.concatenate([at_hours(100.0, h05=1.0), at_hours(100.0, h05=-3.0)])
    rows = seed.by_hour("dnn", 0, forecast(_DAYS[:2], actual, error))
    assert value(rows, "mae", hour=5) == pytest.approx((1 + 3) / 2)
    spread = 2 * statistics.pvariance([20, 30])
    assert value(rows, "r2", hour=5) == pytest.approx(1 - (1**2 + 3**2) / spread)
