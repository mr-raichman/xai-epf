"""The Ljung-Box test of a family's daily errors."""

from collections.abc import Iterable
from typing import NamedTuple

import numpy as np

from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.measures.table import Row, row
from xai_epf.units import UNITLESS


class _Tested(NamedTuple):
    """The test of a series: its Q, its p-value and how many days it has."""

    statistic: float
    value: float
    days: int


def rows(family: str, forecasts: dict[int, Forecast]) -> list[Row]:
    """Return the test of the errors stitched from all the seeds, and of each seed's.

    Of the stitched ones, the autocorrelation at each lag too.
    """
    stitched, correlations = _tested(_daily_errors(forecasts.values()))
    return (
        _of_test(family, stitched)
        + [
            row(
                "autocorrelation",
                family,
                float(correlation),
                UNITLESS,
                subject=str(lag),
                rank=0,
            )
            for lag, correlation in enumerate(correlations, start=1)
        ]
        + [
            one
            for seed, forecast in forecasts.items()
            for one in _of_test(
                family, _tested(_daily_errors([forecast]))[0], seed=seed
            )
        ]
    )


def _of_test(family: str, tested: _Tested, **keys: int) -> list[Row]:
    return [
        row(name, family, value, unit, rank=0, **keys)
        for name, value, unit in (
            ("ljung_box_q", tested.statistic, UNITLESS),
            ("ljung_box_p", tested.value, UNITLESS),
            ("ljung_box_days", tested.days, "dies"),
        )
    ]


def _daily_errors(forecasts: Iterable[Forecast]) -> np.ndarray:
    """Return the mean error of each day, from the first to the last test day.

    Each day takes the error of the first of `forecasts` that tests it, and a day that
    none tests is NaN.
    """
    found = {}
    for forecast in forecasts:
        errors = forecast.error.mean(axis=1)
        found = dict(zip(forecast.days, errors, strict=True)) | found
    span = np.arange(min(found), max(found) + np.timedelta64(1, "D"))
    return np.array([found.get(day, np.nan) for day in span])


def _tested(series: np.ndarray) -> tuple[_Tested, np.ndarray]:
    """Return the Ljung-Box test of a series over the days it has.

    And its autocorrelation at each lag. As R's `Box.test`, with the empty days passed
    to `acf`; with no empty day it is the usual estimator. The p-value is that of a
    chi-square of as many degrees as lags, subtracting none, because the errors are out
    of sample.
    """
    from xai_epf.outside import scipy
    from xai_epf.passes.measures.parameters import LAGS

    x = np.asarray(series, dtype=float) - np.nanmean(series)
    present = int((~np.isnan(x)).sum())
    covariances = []
    for lag in range(LAGS + 1):
        products = x[lag:] * x[: len(x) - lag]
        pairs = ~np.isnan(products)
        # Over the pairs plus the lag, as R's `acf`, which with no empty day is the
        # length of the series.
        covariances.append(products[pairs].sum() / (pairs.sum() + lag))
    correlations = np.clip(np.array(covariances[1:]) / covariances[0], -1, 1)
    statistic = (
        present
        * (present + 2)
        * np.sum(correlations**2 / (present - np.arange(1, LAGS + 1)))
    )
    value = float(scipy.chi_square_tail(statistic, LAGS))
    return _Tested(float(statistic), value, present), correlations
