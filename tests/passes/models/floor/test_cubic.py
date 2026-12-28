"""The tests of the floor."""

import pandas as pd
import pytest

from xai_epf.passes.models.floor import cubic


def _rows(loads: list[float]) -> pd.DataFrame:
    """Return rows of these residual loads, each of its own demand, wind and solar."""
    import numpy as np

    wind = np.arange(len(loads)) * 10.0
    solar = 3 * wind + 7
    return pd.DataFrame(
        {"solar_fcst": solar, "demand_fcst": loads + wind + solar, "wind_fcst": wind}
    )


@pytest.mark.formula(of=cubic.fitted)
def test_the_floor_is_the_cubic_of_the_residual_load() -> None:
    """The floor predicts by the cubic of the demand less the wind and the solar."""
    from xai_epf.passes.models.family import Rows

    # The prices at the training loads are those of 2 + 3 x - x² + 0.5 x³, and four
    # loads or more leave one cubic alone.
    loads = [-2.0, -1.0, 0.0, 1.0, 3.0]
    prices = [2 + 3 * x - x**2 + 0.5 * x**3 for x in loads]
    training = Rows(_rows(loads), pd.Series(prices))
    test = _rows([2.0, 4.0])
    found = cubic.fitted(training, training, test, test, test, 0, {}, 0)
    assert found.predicted == pytest.approx(
        [2 + 3 * 2 - 2**2 + 0.5 * 2**3, 2 + 3 * 4 - 4**2 + 0.5 * 4**3]
    )
