"""The R², the MAE and the rMAE of each fitted model and of each family."""

from collections.abc import Collection
from typing import NamedTuple

from xai_epf.passes.measures.table import Row

# Of a family, by seed and rank.
type _Values = dict[tuple[int, int], float]


class _Metric(NamedTuple):
    name: str
    unit: str
    by_family: dict[str, _Values]
    # What else its rows say.
    keys: dict[str, str]


def rows(
    scores: dict[str, dict[tuple[int, int], dict[str, float]]],
    denominator: str | None,
    complete: Collection[str],
) -> list[Row]:
    """Return the main metrics of Part I, of each model and over the seeds.

    `scores` gives the `"r2"` and the `"mae"` of each fitted model, by family and by
    seed and rank; `denominator`, the family that divides the rMAE, None where there is
    none. The rMAE of a model is its MAE over that of the best configuration of
    `denominator` at the same seed, and where that is missing, it has none. Each family
    of `complete` is told by the best configuration of each seed.
    """
    from xai_epf.units import PRICE_UNITS, UNITLESS

    maes = _of_score(scores, "mae")
    metrics = [
        _Metric("r2", UNITLESS, _of_score(scores, "r2"), {}),
        _Metric("mae", PRICE_UNITS, maes, {}),
    ]
    if denominator is not None:
        divisors = maes[denominator]
        ratios = {family: _over(values, divisors) for family, values in maes.items()}
        keys = {"other_family": denominator}
        metrics.append(_Metric("rmae", UNITLESS, ratios, keys))
    seeds = {
        family: sorted({seed for seed, _ in scores[family]})
        for family in scores
        if family in complete
    }
    return [one for metric in metrics for one in _of_models(metric)] + [
        one for metric in metrics for one in _of_families(metric, seeds)
    ]


def _of_score(
    scores: dict[str, dict[tuple[int, int], dict[str, float]]], name: str
) -> dict[str, _Values]:
    return {
        family: {key: scored[name] for key, scored in fits.items()}
        for family, fits in scores.items()
    }


def _over(values: _Values, divisors: _Values) -> _Values:
    return {
        (seed, rank): value / divisors[seed, 0]
        for (seed, rank), value in values.items()
        if (seed, 0) in divisors
    }


def _of_models(metric: _Metric) -> list[Row]:
    from xai_epf.passes.measures.table import row

    return [
        row(
            metric.name, family, value, metric.unit, seed=seed, rank=rank, **metric.keys
        )
        for family, values in metric.by_family.items()
        for (seed, rank), value in values.items()
    ]


def _of_families(metric: _Metric, seeds: dict[str, list[int]]) -> list[Row]:
    """Return a metric over the `seeds` of each family, none where one lacks it."""
    from xai_epf.passes.measures.seeds import over_seeds

    return [
        one
        for family, found in seeds.items()
        if all((seed, 0) in metric.by_family[family] for seed in found)
        for one in over_seeds(
            metric.name,
            family,
            [metric.by_family[family][seed, 0] for seed in found],
            metric.unit,
            rank=0,
            **metric.keys,
        )
    ]
