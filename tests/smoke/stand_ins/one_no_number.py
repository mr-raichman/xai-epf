"""A polynomial gives no number at the first row it is asked of."""

import numpy as np

_REAL = np.polyval


def _polyval(coefficients: np.ndarray, at: np.ndarray) -> np.ndarray:
    values = _REAL(coefficients, at)
    values[0] = np.nan
    return values


vars(np)["polyval"] = _polyval
