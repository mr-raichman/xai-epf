"""The metrics of a family's forecast at one seed, whole and hour by hour."""

import numpy as np

from xai_epf.passes import accuracy
from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.measures.table import Row, row
from xai_epf.units import PRICE_UNITS, UNITLESS


def whole(
    family: str, seed: int, forecast: Forecast, copies: dict[str, Forecast]
) -> list[Row]:
    """Return the metrics over all the rows, and the rMAE over each of `copies`.

    `copies` gives, by family, the forecast at the same seed. The WMAE averages the
    weeks the partition deals. The Cov-e is NaN if the matrix of the errors has no
    positive determinant.
    """
    import math

    from xai_epf.passes.split import week_of

    actual, predicted, error = forecast.actual, forecast.predicted, forecast.error
    absolute = np.abs(error)
    weeks = week_of(forecast.days)
    mse = accuracy.mse(error)
    sign, logdet = np.linalg.slogdet(error.T @ error / len(error))
    distance, price = _extremes(actual, predicted)
    metrics = [
        ("rmse", math.sqrt(mse), PRICE_UNITS),
        ("mse", mse, "(EUR/MWh)²"),
        ("mdae", float(np.median(absolute)), PRICE_UNITS),
        ("mean_error", float(np.mean(error)), PRICE_UNITS),
        ("wape", float(absolute.sum() / np.abs(actual).sum()), UNITLESS),
        # Hewamalage, Ackermann and Bergmeir (2022).
        (
            "corr",
            float(np.corrcoef(actual.ravel(), predicted.ravel())[0, 1]),
            UNITLESS,
        ),
        # Uniejewski et al. (2016).
        ("wmae", _weekly(absolute, actual, weeks), UNITLESS),
        # The four of Maciejowska, Lipiecki and Uniejewski (2026). The first is the
        # logarithm of the determinant of a 24 by 24 matrix in (EUR/MWh)².
        ("cov_e", float(logdet) if sign > 0 else math.nan, "log (EUR/MWh)⁴⁸"),
        ("corr_f", float(np.mean(_spearman_by_day(actual, predicted))), UNITLESS),
        ("mhd", float(np.mean(distance)), "hores"),
        ("mpd", float(np.mean(price)), PRICE_UNITS),
    ]
    mae = accuracy.mae(error)
    return [
        row(name, family, value, unit, seed=seed, rank=0)
        for name, value, unit in metrics
    ] + [
        row(
            "rmae",
            family,
            mae / accuracy.mae(copy.error),
            UNITLESS,
            other_family=other,
            seed=seed,
            rank=0,
        )
        for other, copy in copies.items()
    ]


def scaled(
    family: str,
    seed: int,
    error: np.ndarray,
    main: str,
    training_mae: float | None,
    training_mse: float | None,
) -> list[Row]:
    """Return the metrics over the error in training of a copy, that of `main`."""
    if training_mae is None or training_mse is None:
        raise ValueError(f"{main} has no error in training at seed {seed}")
    keys = {"other_family": main, "seed": seed, "rank": 0}
    # Hyndman and Koehler (2006), and the RMSSE of Hyndman and Athanasopoulos (2021).
    mase = accuracy.mae(error) / training_mae
    rmsse = float(np.sqrt(accuracy.mse(error) / training_mse))
    return [
        row("mase", family, mase, UNITLESS, **keys),
        row("rmsse", family, rmsse, UNITLESS, **keys),
    ]


def by_hour(family: str, seed: int, forecast: Forecast) -> list[Row]:
    from xai_epf.days import HOURS_PER_DAY

    error, actual = forecast.error, forecast.actual
    return [
        row(name, family, value, unit, hour=hour, seed=seed, rank=0)
        for hour in range(HOURS_PER_DAY)
        for name, value, unit in (
            ("mae", accuracy.mae(error[:, hour]), PRICE_UNITS),
            ("r2", accuracy.r2(error[:, hour], actual[:, hour]), UNITLESS),
        )
    ]


def _weekly(absolute: np.ndarray, actual: np.ndarray, weeks: np.ndarray) -> float:
    """Return the mean over the weeks of the MAE of each over its mean price."""
    return float(
        np.mean(
            [
                absolute[weeks == week].mean() / actual[weeks == week].mean()
                for week in np.unique(weeks)
            ]
        )
    )


def _spearman_by_day(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Return the Spearman correlation of each day between the price and the forecast.

    With the mean ranks of ties, as `scipy.stats.spearmanr`.
    """
    from xai_epf.outside import scipy

    ranks = [scipy.ranks(values) for values in (actual, predicted)]
    ranks = [one - one.mean(axis=1, keepdims=True) for one in ranks]
    return (ranks[0] * ranks[1]).sum(axis=1) / np.sqrt(
        (ranks[0] ** 2).sum(axis=1) * (ranks[1] ** 2).sum(axis=1)
    )


def _extremes(
    actual: np.ndarray, predicted: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return how far off each day's predicted extremes are, in hours and in price.

    For the minimum and the maximum, summed: the hours, from that of the predicted one
    to the nearest of those of the actual one, which can be at more than one hour; and
    the price, the actual at the hour of the predicted one minus the actual at its own,
    in absolute value. A tied predicted one takes the first hour.
    """
    hours = np.arange(actual.shape[1])
    days = np.arange(len(actual))
    distance = price = np.zeros(len(actual))
    for real, forecast in (
        (actual.min(axis=1), predicted.argmin(axis=1)),
        (actual.max(axis=1), predicted.argmax(axis=1)),
    ):
        tied = actual == real[:, None]
        distance = distance + np.where(
            tied, np.abs(hours - forecast[:, None]), np.inf
        ).min(axis=1)
        price = price + np.abs(real - actual[days, forecast])
    return distance, price
