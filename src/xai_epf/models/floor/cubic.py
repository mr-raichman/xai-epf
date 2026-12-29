"""The cubic of the forecast residual load at the hour, and the family it is."""

from typing import Any

import numpy as np
import pandas as pd

from xai_epf.models.family import Family, Fitted, Rows

# That of Trebbien et al. (2023).
_DEGREE = 3

_READS = ("demand_fcst", "wind_fcst", "solar_fcst")


def _fitted(
    training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    _explained: pd.DataFrame,
    _price: pd.DataFrame,
    _seed: int,
    _numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    load, actual = _residual_load(training.X), training.y.to_numpy()
    coefficients = np.polyfit(load, actual, _DEGREE)
    return Fitted(
        np.polyval(coefficients, _residual_load(test)),
        {
            # Kept so that the cubic can be drawn.
            "coefficients": coefficients,
            "load_training": load,
            "actual_training": actual,
        },
    )


def _residual_load(X: pd.DataFrame) -> np.ndarray:
    demand, wind, solar = _READS
    return (X[demand] - X[wind] - X[solar]).to_numpy()


FAMILIES = (
    Family(
        name="floor",
        model="floor",
        meaning="the floor of the merit order, a cubic of the forecast demand less "
        "wind and solar",
        matrix="hourly",
        fixed={"degree": _DEGREE},
        fitted=_fitted,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=True,
        reads=_READS,
    ),
)
