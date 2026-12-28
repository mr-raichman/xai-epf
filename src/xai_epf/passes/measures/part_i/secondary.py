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
    """Return the secondary metrics of Part I, the tests between two families aside.

    `forecasts` gives, by family and by seed, that of the best configuration. Of the
    families, `main` is the copy that divides the main rMAE, None where there is none;
    `secondary`, the copies that divide a secondary one; `tested`, those with the
    Ljung-Box test; and `compared`, those the best MAE of a seed is sought among.
    """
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
    """Return the lowest MAE of each seed that any of some families has."""
    import itertools

    best: dict[int, float] = {}
    for seed, forecast in itertools.chain.from_iterable(map(dict.items, families)):
        mae = accuracy.mae(forecast.error)
        best[seed] = min(mae, best.get(seed, mae))
    return best


def _deviations(
    forecasts: dict[int, Forecast], best: dict[int, float]
) -> dict[int, float]:
    """Return how much above the best MAE of its seed that of each seed is, as a share.

    As in Ziel and Weron (2018); a seed that has no best is left out.
    """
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
    """Return the metrics of a seed, `deviation` None where it has no best to be from.

    `copies` are the forecasts of each copy that divides a secondary rMAE.
    """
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
