"""The unit the contributions of a fitted model are in."""

from collections.abc import Mapping

import numpy as np


def unit(model: Mapping[str, np.ndarray]) -> str:
    """Return the unit of the contributions a fitted model saved, of `units`."""
    return str(model["unit"])
