"""What an elastic net fitted on a matrix is: the numbers of the line it fits."""

from typing import NamedTuple

import numpy as np


class ElasticNetFit(NamedTuple):
    """One coefficient for each column of the matrix, and the constant term.

    And the iterations of the coordinate descent that fitted them.
    """

    coefficients: np.ndarray
    intercept: float
    iterations: int
