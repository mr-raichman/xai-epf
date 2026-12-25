"""Whether a model's explanation, as its file holds it, gives back its prediction.

The base plus the contributions are summed again on what is written, against the margin
of their space plus what rounding to `float32` may have moved.
"""

from collections.abc import Callable

import numpy as np

# What a number can move, relatively, on saving it to `float32`, which is how the tables
# of more than one dimension are saved: half the epsilon of the format.
_ROUNDING = np.finfo(np.float32).eps / 2


def read_back(
    content: bytes,
    stored: Callable[
        [dict[str, np.ndarray]], list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ],
    tolerance: float,
) -> tuple[float, float]:
    """Return the distance and margin of the sum that most exceeds it in a model's file.

    `content` is what the file holds. The margin is `tolerance` plus what the rounding
    to `float32` can have moved the terms of the sum, and a distance within the margin
    means the file returns what it explains. `stored` is the family's function that
    gives the sums of the file.
    """
    from xai_epf.door import unpacked

    worst = []
    for total, magnitude, predicted in stored(unpacked(content)):
        target = np.asarray(predicted, dtype=np.float64)
        distance = np.abs(total - target).ravel()
        margin = (tolerance + _ROUNDING * (magnitude + np.abs(target))).ravel()
        # `argmax` and not `nanargmax`: a sum that is not a number must win.
        index = int(np.argmax(distance - margin))
        worst.append((float(distance[index]), float(margin[index])))
    return max(worst, key=lambda pair: np.nan_to_num(pair[0] - pair[1], nan=np.inf))
