"""How the forecast of some days is made of its errors, for the tests of its metrics."""

import numpy as np
from numpy.typing import ArrayLike

from xai_epf.inputs.days import HOURS_PER_DAY
from xai_epf.passes.fitted_model import Forecast

# A day that is 1 and -1 in turn.
WAVE = np.array([1.0, -1.0] * (HOURS_PER_DAY // 2))

_NONE = np.array([], dtype="datetime64[D]")


def forecast(days: ArrayLike, actual: ArrayLike, error: ArrayLike) -> Forecast:
    """Return the forecast of `days` that errs by `error` from the price, `actual`.

    Both are by day and hour, or what fills them.
    """
    tested = np.asarray(days, dtype="datetime64[D]")
    shape = (len(tested), HOURS_PER_DAY)
    price = np.broadcast_to(np.asarray(actual, dtype=float), shape).copy()
    return Forecast(_NONE, _NONE, tested, price - np.asarray(error), price, None, None)


def rising(means: list[float]) -> np.ndarray:
    """Return the prices of a day of each mean, which rise 0.1 each hour."""
    return np.array(means)[:, np.newaxis] + (np.arange(HOURS_PER_DAY) - 11.5) * 0.1


def by_day(values: list[float]) -> np.ndarray:
    """Return a table whose hours of a day are all worth the day's value."""
    return np.repeat(np.array(values)[:, np.newaxis], HOURS_PER_DAY, axis=1)


def at_hours(rest: float, **hours: float) -> np.ndarray:
    """Return a day worth `rest`, but at the hours said, `h05` that of 5."""
    day = np.full((1, HOURS_PER_DAY), rest)
    for hour, value in hours.items():
        day[0, int(hour[1:])] = value
    return day
