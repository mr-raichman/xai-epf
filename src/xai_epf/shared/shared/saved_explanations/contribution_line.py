"""The line of a group's contribution against its value, with its slope per GW."""

from collections.abc import Mapping

import numpy as np


def line(
    model: Mapping[str, np.ndarray], values: np.ndarray, name: str
) -> tuple[float, float]:
    """Return the slope per GW and the intercept of `name`'s contribution line."""
    from xai_epf.shared.shared.per_gw import PER_GW
    from xai_epf.shared.shared.saved_explanations.contribution_pairs import pairs

    x, y = (np.asarray(one, dtype=np.float64) for one in pairs(model, values, name))
    # In `float64`: with the saved `float32`, `polyfit` fits in `float32`.
    slope, intercept = np.polyfit(x / PER_GW, y, 1)
    return float(slope), float(intercept)
