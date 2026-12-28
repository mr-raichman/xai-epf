"""Which day each forecast copies.

It copies from every day of the price, and not from the matrix, which has no input of
the week before.
"""

from typing import Any

import numpy as np
import pandas as pd

from xai_epf.passes.models.family import Fitted, Rows

# Days on which the similar forecast takes the day before; the rest take the week
# before. Monday is 0.
WEEKDAYS_FROM_YESTERDAY = (1, 2, 3, 4)

WEEK_LAG = 7
DAY_LAG = 1


def similar_day(
    _training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    _explained: pd.DataFrame,
    price: pd.DataFrame,
    _seed: int,
    _numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    days = pd.DatetimeIndex(test.index)
    from_yesterday = days.dayofweek.isin(WEEKDAYS_FROM_YESTERDAY)
    copied = np.where(
        from_yesterday[:, None],
        _copied(price, days, DAY_LAG),
        _copied(price, days, WEEK_LAG),
    )
    return Fitted(copied.ravel(), {})


def previous_week(
    training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    _explained: pd.DataFrame,
    price: pd.DataFrame,
    _seed: int,
    _numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    """Copy the same hour a week before, and score the copy on the training days too.

    That is the scale of the MASE of Hyndman and Koehler (2006) and of the RMSSE.
    """
    from xai_epf.passes import accuracy

    error = training.y.to_numpy() - _copied(price, training.X.index, WEEK_LAG)
    return Fitted(
        _copied(price, test.index, WEEK_LAG).ravel(),
        {},
        training_mae=accuracy.mae(error),
        training_mse=accuracy.mse(error),
    )


def previous_day(
    _training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    _explained: pd.DataFrame,
    price: pd.DataFrame,
    _seed: int,
    _numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    return Fitted(_copied(price, test.index, DAY_LAG).ravel(), {})


def _copied(price: pd.DataFrame, days: pd.Index, lag: int) -> np.ndarray:
    """Return the price of the same hour of `lag` days before, `(days, hours)`."""
    from xai_epf.days import lagged

    return lagged(price, lag, days).to_numpy(dtype=float)
