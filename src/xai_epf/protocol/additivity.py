"""Whether an explanation gives back the prediction it explains, within a margin.

What it gives back is its base plus its contributions.
"""

import numpy as np
from numpy.typing import ArrayLike

from xai_epf.inputs.units import PRICE_UNITS, TRANSFORMED_UNITS
from xai_epf.models.family import Interactions

_MARGINS = {
    # The absolute one of the checks of shap 0.52, in `TreeExplainer` and in
    # `DeepExplainer`.
    PRICE_UNITS: 1e-2,
    # In EUR/MWh it is worth its value times the scale of the hour's price, tens of
    # euros, and times the derivative of `sinh`, from 1 to 1.5 near zero: the order of
    # the one above.
    TRANSFORMED_UNITS: 1e-4,
}

# What a number can move, relatively, on being rounded to `float32`, as the file of a
# fitted model holds its tables: half the epsilon of the format.
_ROUNDING = np.finfo(np.float32).eps / 2


def margin(unit: str) -> float:
    return _MARGINS[unit]


def strayed(
    base: np.ndarray | float,
    values: np.ndarray,
    prediction: np.ndarray,
    expected_base: np.ndarray | None,
    interactions: Interactions | None,
) -> float:
    """Hold each row of interactions to the contribution of its column, their sum."""
    found = [_distance(base, values, 1, prediction)]
    if expected_base is not None:
        # Uncast, as they come: another precision may move the last digit told.
        found.append(np.abs(base - expected_base).max())
    if interactions is not None:
        rows, by_pair = interactions
        found.append(_distance(0.0, by_pair, 2, values[rows]))
    # NumPy's, because Python's `max` passes over a NaN.
    return float(np.max(found))


def read_back(
    base: np.ndarray,
    values: np.ndarray,
    prediction: np.ndarray,
    interactions: Interactions | None,
    unit: str,
) -> tuple[float, float]:
    """Return the distance and the margin of the sum that most exceeds its margin.

    The expected base is not checked, as no file holds it.
    """
    allowed = margin(unit)
    found = [_worst(base, values, 1, prediction, allowed)]
    if interactions is not None:
        rows, by_pair = interactions
        found.append(_worst(0.0, by_pair, 2, values[rows], allowed))
    return max(found, key=lambda pair: np.nan_to_num(pair[0] - pair[1], nan=np.inf))


def refuse_past(said: str, rank: int, distance: float, margin: float) -> None:
    from xai_epf import Refusal

    # `not ... <=` and not `>`, so that a NaN is refused too.
    if not distance <= margin:
        raise Refusal(
            f"the {said} of the configuration {rank} does not return the prediction: "
            f"it strays {distance:.2g} from it, more than the margin of {margin:.2g}"
        )


def _worst(
    base: ArrayLike, values: ArrayLike, axis: int, expected: ArrayLike, allowed: float
) -> tuple[float, float]:
    total, magnitude = _summed(base, values, axis)
    target = np.asarray(expected, dtype=np.float64).ravel()
    distance = np.abs(total.ravel() - target)
    bound = magnitude.ravel() + np.abs(target)
    # Rounding moves no infinite term, whose margin would be infinite too.
    margins = allowed + _ROUNDING * np.where(np.isfinite(bound), bound, 0.0)
    # `argmax` and not `nanargmax`: a sum that is not a number must win.
    index = int(np.argmax(distance - margins))
    return float(distance[index]), float(margins[index])


def _distance(
    base: ArrayLike, values: ArrayLike, axis: int, expected: ArrayLike
) -> float:
    total, _ = _summed(base, values, axis)
    return np.abs(total - np.asarray(expected)).max()


def _summed(
    base: ArrayLike, values: ArrayLike, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return beside the sum what bounds how far `float32` can have rounded it."""
    base = np.asarray(base, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    return base + values.sum(axis=axis), np.abs(base) + np.abs(values).sum(axis=axis)
