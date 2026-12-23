"""The three naive forecasts of Lago et al. (2021), and their pass.

Nothing is fitted: each one copies a day that was already known. They are scored and not
explained.
"""

import numpy as np

# Days on which the similar forecast takes the day before; the rest take the week
# before. Monday is 0.
_WEEKDAYS_FROM_YESTERDAY = (1, 2, 3, 4)

_WEEK_LAG = 7
_DAY_LAG = 1


def _copied(price, days, lag):
    from epf.run.lagged import lagged

    return lagged(price, lag, days).to_numpy(dtype=float)


def _similar_day(price, days):
    """Return the day before from Tuesday to Friday, and a week before for the rest."""
    yesterday = days.dayofweek.isin(_WEEKDAYS_FROM_YESTERDAY)
    return np.where(
        yesterday[:, None], _previous_day(price, days), _previous_week(price, days)
    )


def _previous_week(price, days):
    """Return the price of the same hour a week before, `(days, hours)`."""
    return _copied(price, days, _WEEK_LAG)


def _previous_day(price, days):
    """Return the price of the same hour of the day before, `(days, hours)`."""
    return _copied(price, days, _DAY_LAG)


# Each forecast is a family, with the function that copies, the days it copies, which is
# what its record says of it, and the rMAE it divides: that of each family is over the
# copy of the week before, as in Lago et al. (2021), and the other two give a secondary
# one.
_FORECASTS = {
    "naive_similar_day": (
        _similar_day,
        {
            "lag": _DAY_LAG,
            "weekdays_from_yesterday": _WEEKDAYS_FROM_YESTERDAY,
            "lag_otherwise": _WEEK_LAG,
        },
        "secondary",
    ),
    "naive_previous_week": (_previous_week, {"lag": _WEEK_LAG}, "main"),
    "naive_previous_day": (_previous_day, {"lag": _DAY_LAG}, "secondary"),
}

# Each family, as a pass plans it: the days it copies, and no search. The Ljung-Box test
# of their errors is not made, because they fit nothing.
FAMILIES = {
    name: {
        "fixed": numbers,
        "kept": 0,
        "searched_as": name,
        "ljung_box_tested": False,
        "interpreted": False,
        "benchmark": True,
        "denominator": denominator,
    }
    for name, (_, numbers, denominator) in _FORECASTS.items()
}


def _fitted(family, price, y, parts):
    """Copy the family's forecast to the test days of the matrix.

    The one that divides the rMAE, `"main"`, also saves the MAE and the MSE of its copy
    on the training days of the matrix, `training_mae` and `training_mse`, in EUR/MWh
    and in (EUR/MWh)².
    """
    from epf.run.shared.fitted_model import Fitted

    forecast, _, denominator = _FORECASTS[family]
    arrays = {}
    if denominator == "main":
        # The scale of the MASE of Hyndman and Koehler (2006) and of the RMSSE, over the
        # training.
        days = y.index[y.index.isin(parts.training)]
        error = y.loc[days].to_numpy() - forecast(price, days)
        arrays = {
            "training_mae": np.mean(np.abs(error)),
            "training_mse": np.mean(error**2),
        }
    # The test days of the matrix, on which all the families are scored.
    days = y.index[y.index.isin(parts.test)]
    return Fitted(forecast(price, days).ravel(), y.loc[days].to_numpy().ravel(), arrays)


def train(family, folder, seed, configuration, explained_days, built):
    """Copy, score and save a configuration of a seed's plan.

    `explained_days` does nothing there, because the family explains nothing, and
    `built` are the pass's matrices.
    """
    from epf.run.shared import partition
    from epf.run.shared.record import save_model
    from epf.shared.family_folders import family_files

    # The price is copied from the series, and not from the matrix, where the week
    # before is no input.
    price, y = built.price, built.actual
    parts = partition.partition(built, seed)
    rank = configuration["rank"]
    fitted = _fitted(family, price, y, parts)
    path = folder / family_files.MODEL.format(seed=seed, rank=rank)
    save_model(path, parts, None, fitted, rank)
