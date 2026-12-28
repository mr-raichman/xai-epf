"""The tests of the accuracy of a forecast."""

import numpy as np
import pytest

from xai_epf.passes import accuracy


@pytest.mark.formula(of=accuracy.mae)
def test_the_mae_is_the_mean_of_the_errors_without_their_sign() -> None:
    """The MAE is the mean of the absolute errors."""
    assert accuracy.mae(np.array([1.0, -2.0, 6.0])) == (1 + 2 + 6) / 3


@pytest.mark.formula(of=accuracy.mse)
def test_the_mse_is_the_mean_of_the_squared_errors() -> None:
    """The MSE is the mean of the squares of the errors."""
    error = np.array([1.0, -2.0, 6.0])
    assert accuracy.mse(error) == pytest.approx((1**2 + 2**2 + 6**2) / 3)


@pytest.mark.formula(of=accuracy.r2)
def test_the_r2_is_what_the_errors_leave_of_the_price_s_spread() -> None:
    """The R² is 1 less the squared errors over the price's squares about its mean."""
    import statistics

    error, actual = np.array([1.0, -2.0, 3.0]), np.array([20.0, 40.0, 60.0])
    spread = 3 * statistics.pvariance([20, 40, 60])
    assert accuracy.r2(error, actual) == 1 - (1**2 + 2**2 + 3**2) / spread
