"""Which day each forecast copies, a family each.

It copies from every day of the price, and not from the matrix, which has no input of
the week before.
"""

from typing import Any

import numpy as np
import pandas as pd

from xai_epf.models.family import Family, Fitted, Rows

# Days on which the similar forecast takes the day before, Monday 0; the rest take the
# week before.
_WEEKDAYS_FROM_YESTERDAY = (1, 2, 3, 4)

_WEEK_LAG = 7
_DAY_LAG = 1


def _similar_day(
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
    from_yesterday = days.dayofweek.isin(_WEEKDAYS_FROM_YESTERDAY)
    copied = np.where(
        from_yesterday[:, None],
        _copied(price, days, _DAY_LAG),
        _copied(price, days, _WEEK_LAG),
    )
    return Fitted(copied.ravel(), {})


def _previous_week(
    training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    _explained: pd.DataFrame,
    price: pd.DataFrame,
    _seed: int,
    _numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    from xai_epf.models import accuracy

    error = training.y.to_numpy() - _copied(price, training.X.index, _WEEK_LAG)
    return Fitted(
        _copied(price, test.index, _WEEK_LAG).ravel(),
        {},
        # The scale of the MASE of Hyndman and Koehler (2006), and of the RMSSE.
        training_mae=accuracy.mae(error),
        training_mse=accuracy.mse(error),
    )


def _previous_day(
    _training: Rows,
    _validation: Rows,
    test: pd.DataFrame,
    _explained: pd.DataFrame,
    price: pd.DataFrame,
    _seed: int,
    _numbers: dict[str, Any],
    _rank: int,
) -> Fitted:
    return Fitted(_copied(price, test.index, _DAY_LAG).ravel(), {})


def _copied(price: pd.DataFrame, days: pd.Index, lag: int) -> np.ndarray:
    from xai_epf.inputs.days import lagged

    return lagged(price, lag, days).to_numpy(dtype=float)


# The Ljung-Box test of their errors is not made, because they fit nothing. The rMAE of
# each family is over the copy of the week before, as in Lago et al. (2021), and the
# other two give a secondary one.
FAMILIES = (
    Family(
        name="naive_similar_day",
        model="naive",
        meaning="the previous day's price, and from Saturday to Monday that of the "
        "week before",
        matrix="daily",
        fixed={
            "lag": _DAY_LAG,
            "weekdays_from_yesterday": _WEEKDAYS_FROM_YESTERDAY,
            "lag_otherwise": _WEEK_LAG,
        },
        fitted=_similar_day,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=False,
        denominator="secondary",
    ),
    Family(
        name="naive_previous_week",
        model="naive",
        meaning="the price of the same hour a week before",
        matrix="daily",
        fixed={"lag": _WEEK_LAG},
        fitted=_previous_week,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=False,
        denominator="main",
    ),
    Family(
        name="naive_previous_day",
        model="naive",
        meaning="the price of the same hour the day before",
        matrix="daily",
        fixed={"lag": _DAY_LAG},
        fitted=_previous_day,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=False,
        denominator="secondary",
    ),
)
