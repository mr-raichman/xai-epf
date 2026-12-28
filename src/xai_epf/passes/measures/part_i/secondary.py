"""The secondary metrics of each family, and how far each is above the best."""

from collections.abc import Collection

from xai_epf.passes import accuracy
from xai_epf.passes.fitted_model import Forecast
from xai_epf.passes.measures.table import Row, row
from xai_epf.units import UNITLESS


def rows(
    forecasts: dict[str, dict[int, Forecast]],
    main: str | None,
    secondary: Collection[str],
    tested: Collection[str],
    compared: Collection[str],
) -> list[Row]:
    """Of the copies, `main` divides the main rMAE, and `secondary`, the others."""
    import numpy as np

    from xai_epf.passes.measures.part_i import breakdowns, ljung_box

    limits = breakdowns.price_limits(
        [forecast for by_seed in forecasts.values() for forecast in by_seed.values()]
    )
    best = _best_maes([forecasts[family] for family in compared])
    copies = {family: forecasts[family] for family in secondary}
    found = []
    for family, by_seed in forecasts.items():
        deviations = _deviations(by_seed, best)
        found += _of_seeds(family, by_seed, copies, deviations)
        if main is not None:
            found += _over_main(family, by_seed, main, forecasts[main])
            found += breakdowns.rows(family, by_seed, main, forecasts[main], limits)
        if deviations:
            mean = float(np.mean(list(deviations.values())))
            found.append(
                row("deviation_from_best_mean", family, mean, UNITLESS, rank=0)
            )
        if family in tested:
            found += ljung_box.rows(family, by_seed)
    return found + breakdowns.limit_rows(limits)


def _best_maes(families: list[dict[int, Forecast]]) -> dict[int, float]:
    import itertools

    best: dict[int, float] = {}
    for seed, forecast in itertools.chain.from_iterable(map(dict.items, families)):
        mae = accuracy.mae(forecast.error)
        best[seed] = min(mae, best.get(seed, mae))
    return best


def _deviations(
    forecasts: dict[int, Forecast], best: dict[int, float]
) -> dict[int, float]:
    """How far above the best of its seed, as a share, as in Ziel and Weron (2018)."""
    return {
        seed: accuracy.mae(forecast.error) / best[seed] - 1
        for seed, forecast in forecasts.items()
        if seed in best
    }


def _of_seeds(
    family: str,
    forecasts: dict[int, Forecast],
    copies: dict[str, dict[int, Forecast]],
    deviations: dict[int, float],
) -> list[Row]:
    return [
        one
        for seed, forecast in forecasts.items()
        for one in _of_seed(family, seed, forecast, copies, deviations.get(seed))
    ]


def _of_seed(
    family: str,
    seed: int,
    forecast: Forecast,
    copies: dict[str, dict[int, Forecast]],
    deviation: float | None,
) -> list[Row]:
    from xai_epf.passes.measures.part_i.seed import by_hour, whole

    beside = {name: fits[seed] for name, fits in copies.items() if seed in fits}
    found = whole(family, seed, forecast, beside)
    if deviation is not None:
        found.append(
            row("deviation_from_best", family, deviation, UNITLESS, seed=seed, rank=0)
        )
    return found + by_hour(family, seed, forecast)


def _over_main(
    family: str, forecasts: dict[int, Forecast], main: str, copies: dict[int, Forecast]
) -> list[Row]:
    from xai_epf.passes.measures.part_i.seed import scaled

    return [
        one
        for seed, forecast in forecasts.items()
        if seed in copies
        for one in scaled(
            family,
            seed,
            forecast.error,
            main,
            copies[seed].training_mae,
            copies[seed].training_mse,
        )
    ]
