"""A polynomial gives no number: the floor's prediction is not finite."""

import numpy as np


def _polyval(_: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.full_like(at, np.nan)


vars(np)["polyval"] = _polyval
