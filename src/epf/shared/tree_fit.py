"""What a tree fitted tells before it is let go, as arrays and numbers."""

from typing import NamedTuple

import numpy as np


class TreeFit(NamedTuple):
    """The trees it keeps, and what was asked of it.

    Of each rows asked, the prediction, the attribution of the prediction, the
    contributions and the base, and the interactions, each in the order asked.
    """

    trees: int
    predictions: list[np.ndarray]
    attributions: list[tuple[np.ndarray, float]]
    interactions: list[np.ndarray]
