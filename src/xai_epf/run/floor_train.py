"""The floor of the merit order of Trebbien et al. (2023), and its fit.

A cubic polynomial of the forecast residual load at the hour. It is scored and not
explained.
"""

from typing import Any

import pandas as pd

from xai_epf.run.shared.fitted_model import Fitted

# Name of the model and of its family.
_NAME = "floor"

# Degree of the polynomial, the cubic of Trebbien et al. (2023).
_FLOOR_DEGREE = 3

# The columns it reads from the hourly matrix, without which it is not fitted.
_READS = ("demand_fcst", "wind_fcst", "solar_fcst")

# The family, as a pass plans it: the degree, no search, and what it reads.
FAMILIES: dict[str, dict[str, Any]] = {
    _NAME: {
        "fixed": {"degree": _FLOOR_DEGREE},
        "kept": 0,
        "searched_as": _NAME,
        "ljung_box_tested": True,
        "interpreted": False,
        "benchmark": True,
        "reads": _READS,
    }
}


def fitted(
    X: pd.DataFrame,
    actual: pd.DataFrame,
    training_days: pd.DatetimeIndex,
    test_days: pd.DatetimeIndex,
) -> Fitted:
    """Fit the cubic with the training rows and predict the test ones from it.

    `actual` is the price in days by hours, which the floor predicts also where the
    other families predict the distance to the reference. It also returns the
    coefficients and the training rows, to draw the cubic from them.
    """
    import numpy as np

    training, test = X.index.isin(training_days), X.index.isin(test_days)
    demand, wind, solar = _READS
    load = (X[demand] - X[wind] - X[solar]).to_numpy()
    y = actual.to_numpy().ravel()
    coefficients = np.polyfit(load[training], y[training], _FLOOR_DEGREE)
    return Fitted(
        np.polyval(coefficients, load[test]),
        y[test],
        {
            "coefficients": coefficients,
            "load_training": load[training],
            "actual_training": y[training],
        },
    )
