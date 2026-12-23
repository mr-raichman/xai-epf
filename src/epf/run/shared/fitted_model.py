"""What fitting any family at a seed and a configuration gives."""

from collections.abc import Callable, Mapping
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike


class Fitted(NamedTuple):
    """The prediction and the price of the test rows, and what is saved of the fit.

    The prediction and the price are in the same order. `arrays` is what is saved of the
    explanation; `gap`, the worst residual of the explanation against the prediction it
    explains, with the margin that falls to it, `tolerance`; and `stored`, of the
    explained ones, gives of the saved file the sums that are made again on it, each the
    sum, its magnitude and what it must return. A comparison benchmark explains nothing
    and leaves the residual at zero, which its file saves too.
    """

    predicted: np.ndarray
    actual: np.ndarray
    arrays: Mapping[str, ArrayLike]
    gap: float = 0.0
    tolerance: float = 0.0
    stored: (
        Callable[
            [dict[str, np.ndarray]], list[tuple[np.ndarray, np.ndarray, np.ndarray]]
        ]
        | None
    ) = None
