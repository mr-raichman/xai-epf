"""A family's error over the copy's, by hour, by year and by decile of the price."""

import math
from collections.abc import Collection

import numpy as np

from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.measures.table import Row, row

# The limits of the ten parts of the price, as shares of its rows.
_DECILES = np.linspace(0, 1, 11)

# The rMAE of each bin of a breakdown, by the breakdown's measure.
type _Ratios = dict[str, dict[int, float]]


def price_limits(forecasts: list[Forecast]) -> np.ndarray:
    """Return the limits of the ten parts of the price of all the test days.

    Each day and hour counts there once, however many of `forecasts` test it.
    """
    _, first = np.unique(
        np.concatenate([forecast.days for forecast in forecasts]), return_index=True
    )
    return np.quantile(
        np.concatenate([forecast.actual for forecast in forecasts])[first], _DECILES
    )


def limit_rows(limits: np.ndarray) -> list[Row]:
    from xai_epf.units import PRICE_UNITS

    return [
        row("price_decile_top", None, float(top), PRICE_UNITS, subject=str(decile))
        for decile, top in enumerate(limits[1:], start=1)
    ]


def rows(
    family: str,
    forecasts: dict[int, Forecast],
    main: str,
    copies: dict[int, Forecast],
    limits: np.ndarray,
) -> list[Row]:
    """Return the rMAE of each bin at each seed, and its mean over the seeds.

    `copies` are the forecasts of `main`, the copy, by seed, and `limits` those of the
    ten parts of the price. A bin with no row is NaN, and the mean is that of the seeds
    that have rows in it.
    """
    from xai_epf.passes.measures.seeds import common_seeds

    seeds = common_seeds(forecasts, copies)
    if not seeds:
        return []
    for seed in seeds:
        if not np.array_equal(forecasts[seed].days, copies[seed].days):
            raise ValueError(
                f"{family} and {main} do not have the same test days at seed {seed}"
            )
    years = np.unique(
        np.concatenate([_years(forecast.days) for forecast in forecasts.values()])
    )
    by_seed = {
        seed: _ratios(forecasts[seed], copies[seed], years.tolist(), limits)
        for seed in seeds
    }
    return [
        one
        for seed, ratios in by_seed.items()
        for one in _of_ratios(family, main, ratios, seed=seed)
    ] + _of_ratios(family, main, _means(list(by_seed.values())))


def _ratios(
    forecast: Forecast, copy: Forecast, years: list[int], limits: np.ndarray
) -> _Ratios:
    from xai_epf.days import HOURS_PER_DAY

    shape = forecast.actual.shape
    hour = np.broadcast_to(np.arange(HOURS_PER_DAY), shape)
    year = np.broadcast_to(_years(forecast.days)[:, None], shape)
    decile = np.clip(
        np.searchsorted(limits, forecast.actual, side="right"), 1, len(_DECILES) - 1
    )
    error, copied = forecast.error, copy.error
    return {
        "rmae": _binned(error, copied, hour, range(HOURS_PER_DAY)),
        "rmae_year": _binned(error, copied, year, years),
        "rmae_decile": _binned(error, copied, decile, range(1, len(_DECILES))),
    }


def _years(days: np.ndarray) -> np.ndarray:
    return days.astype("datetime64[Y]").astype(int) + 1970


def _binned(
    error: np.ndarray, copied: np.ndarray, bins: np.ndarray, named: Collection[int]
) -> dict[int, float]:
    """Return the MAE of `error` over that of `copied` in each bin of `named`.

    `bins` is the bin of each row, and a bin with no row is NaN.
    """
    from xai_epf.passes import accuracy

    return {
        one: accuracy.mae(error[bins == one]) / accuracy.mae(copied[bins == one])
        if np.any(bins == one)
        else math.nan
        for one in named
    }


def _means(by_seed: list[_Ratios]) -> _Ratios:
    return {
        measure: {
            one: _mean([ratios[measure][one] for ratios in by_seed]) for one in values
        }
        for measure, values in by_seed[0].items()
    }


def _mean(ratios: list[float]) -> float:
    present = [ratio for ratio in ratios if not math.isnan(ratio)]
    return float(np.mean(present)) if present else math.nan


def _of_ratios(family: str, main: str, ratios: _Ratios, **keys: int) -> list[Row]:
    from xai_epf.units import UNITLESS

    return [
        row(
            measure,
            family,
            value,
            UNITLESS,
            other_family=main,
            rank=0,
            **keys,
            **({"hour": one} if measure == "rmae" else {"subject": str(one)}),
        )
        for measure, values in ratios.items()
        for one, value in values.items()
    ]
