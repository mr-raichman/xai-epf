"""What a network fitted tells before it is let go, as arrays and numbers."""

from typing import NamedTuple

import numpy as np


class NetworkFit(NamedTuple):
    """The epoch it keeps, counted from 1, and what was asked of it.

    Of each rows asked, the loss, the prediction and the attribution, the contributions
    and the base, each in the order asked.
    """

    epoch: int
    losses: list[float]
    predictions: list[np.ndarray]
    attributions: list[tuple[np.ndarray, np.ndarray]]
