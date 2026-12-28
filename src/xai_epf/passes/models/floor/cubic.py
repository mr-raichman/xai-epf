"""The cubic of the forecast residual load at the hour."""

from typing import Any

import numpy as np
import pandas as pd

from xai_epf.passes.models.family import Fitted, Rows

# Degree of the polynomial, the cubic of Trebbien et al. (2023).
DEGREE = 3

# The columns the residual load is made of.
READS = ("demand_fcst", "wind_fcst", "solar_fcst")


def fitted(
    training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    _explained: pd.DataFrame,
    _price: pd.DataFrame,
    _seed: int,
    _numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    """Fit the cubic to the training rows and predict the test ones from it.

    The coefficients and the training rows are kept so that the cubic can be drawn.
    """
    load, actual = _residual_load(training.X), training.y.to_numpy()
    coefficients = np.polyfit(load, actual, DEGREE)
    return Fitted(
        np.polyval(coefficients, _residual_load(test)),
        {
            "coefficients": coefficients,
            "load_training": load,
            "actual_training": actual,
        },
    )


def _residual_load(X: pd.DataFrame) -> np.ndarray:
    demand, wind, solar = READS
    return (X[demand] - X[wind] - X[solar]).to_numpy()
