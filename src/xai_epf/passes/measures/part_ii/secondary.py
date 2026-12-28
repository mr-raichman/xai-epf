"""The secondary measures: how alike the models, the seeds and the families are."""

import itertools
import math

import numpy as np

from xai_epf.outside import scipy
from xai_epf.passes.measures.part_ii import seed_means
from xai_epf.passes.measures.part_ii.model import Summary
from xai_epf.passes.measures.part_ii.seed_means import Means
from xai_epf.passes.measures.table import Row, row
from xai_epf.units import UNITLESS

# What each fitted model says of each name, by seed and rank.
type _Told = dict[tuple[int, int], dict[str, float]]

# What a family says at a seed: the share of each group and the slope of each series.
type _Said = tuple[np.ndarray, np.ndarray]


def spearman_pairs(models: list[Summary]) -> np.ndarray:
    """Return the Spearman correlation of the groups' shares of each pair of models."""
    pairs = np.triu_indices(len(models), k=1)
    # Without any pair, as of a single model, there is nothing to correlate.
    if not len(pairs[0]):
        return np.array([])
    table = np.array([list(one.shares.values()) for one in models])
    return scipy.rank_correlations(table)[pairs]


def rows(
    summaries: dict[str, dict[tuple[int, int], Summary | None]],
    stabilities: dict[str, dict[int, dict[str, tuple[float, float]]]],
    counters: dict[str, dict[tuple[int, int], float]],
    pairs: dict[str, np.ndarray],
) -> list[Row]:
    """Return the secondary measures of Part II.

    `summaries` and `counters`, the day counter's share, are by family and by seed and
    rank; `stabilities`, by family and seed, the deviation and the magnitude of each
    group; and `pairs`, by family, the Spearman correlation of each pair of its models.
    A model with no contribution does not enter.
    """
    kept = {
        family: {key: found for key, found in models.items() if found}
        for family, models in summaries.items()
    }
    explained = {family: models for family, models in kept.items() if models}
    return (
        [
            one
            for family, models in explained.items()
            for one in _of_family(family, models, stabilities[family], pairs[family])
        ]
        + _between_families(
            {family: seed_means.by_seed(summaries[family]) for family in explained}
        )
        + [
            row("counter_share", family, value, UNITLESS, seed=seed, rank=rank)
            for family, shares in counters.items()
            for (seed, rank), value in shares.items()
        ]
    )


def _of_family(
    family: str,
    models: dict[tuple[int, int], Summary],
    stabilities: dict[int, dict[str, tuple[float, float]]],
    pairs: np.ndarray,
) -> list[Row]:
    from xai_epf.passes.measures.part_ii import stability

    shares = {key: one.shares for key, one in models.items()}
    slopes = {key: one.slopes for key, one in models.items()}
    unit = next(iter(models.values())).unit
    own_hour = {key: one.own_hour for key, one in models.items()}
    late_evening = {key: one.late_evening for key, one in models.items()}
    return (
        _of_models("model_share", family, shares, UNITLESS)
        + _of_models("model_slope", family, slopes, f"{unit} per GW")
        + _orders(family, list(shares.values()), pairs)
        + stability.rows(family, stabilities, unit)
        + _flips(family, [one.magnitudes for one in models.values()])
        + _between("between_seeds_share", family, shares)
        + _between("between_seeds_slope", family, slopes)
        + _by_hour("own_hour", family, own_hour, unit)
        + _by_hour("late_evening", family, late_evening, unit)
    )


def _of_models(measure: str, family: str, told: _Told, unit: str) -> list[Row]:
    return [
        row(measure, family, value, unit, seed=seed, rank=rank, subject=name)
        for (seed, rank), found in told.items()
        for name, value in found.items()
    ]


def _orders(
    family: str, shares: list[dict[str, float]], pairs: np.ndarray
) -> list[Row]:
    """Return how alike the models of a family rank the groups, by the `shares` of each.

    The mean correlation of `pairs`, those of each two models, of Caraker et al.
    (2026b), and how many models have each order.
    """
    import collections

    alike = float(np.mean(pairs)) if len(pairs) else math.nan
    orders = collections.Counter(map(_order, shares))
    return [row("spearman_mean", family, alike, UNITLESS)] + [
        row("group_order", family, count, UNITLESS, subject=written)
        for written, count in orders.most_common()
    ]


def _order(shares: dict[str, float]) -> str:
    """Return the order of the groups by their share, `a > b`, and `a = b` if equal."""
    names = sorted(shares, key=lambda name: -shares[name])
    written = names[0]
    for before, name in itertools.pairwise(names):
        written += f" {'=' if shares[before] == shares[name] else '>'} {name}"
    return written


def _pairs(count: int) -> list[tuple[int, int]]:
    """Return each pair of positions among `count`, the first before the second."""
    return list(itertools.combinations(range(count), 2))


def _flips(family: str, magnitudes: list[dict[str, float]]) -> list[Row]:
    """Return the share of the models that change the order of each pair of groups.

    As Caraker et al. (2026a): the sign of the difference of magnitude of each model,
    against that of the mean. Two groups tied in a model count there as a change.
    """
    table = np.array([list(one.values()) for one in magnitudes])
    apart = table[:, :, None] - table[:, None, :]
    flips = (np.sign(apart) != np.sign(apart.mean(axis=0))).mean(axis=0)
    names = list(magnitudes[0])
    return [
        row(
            "flip_rate",
            family,
            float(flips[i, j]),
            UNITLESS,
            subject=names[i],
            other_subject=names[j],
        )
        for i, j in _pairs(len(names))
    ]


def _between(measure: str, family: str, told: _Told) -> list[Row]:
    """Return how much of what the models say of each name is between the seeds."""
    seeds = np.array([seed for seed, _ in told])
    return [
        row(
            measure,
            family,
            _between_seeds(np.array([found[name] for found in told.values()]), seeds),
            UNITLESS,
            subject=name,
        )
        for name in next(iter(told.values()))
    ]


def _between_seeds(values: np.ndarray, seeds: np.ndarray) -> float:
    """Return the share of the sum of squares of some values that is between seeds.

    The rest is within each seed, among its configurations. Values all equal, like the
    slope of a series that no model reads, have no dispersion to split, and return NaN.
    """
    from xai_epf.passes.accuracy import squares

    centre = values.mean()
    between = sum(
        (seeds == seed).sum() * (values[seeds == seed].mean() - centre) ** 2
        for seed in np.unique(seeds)
    )
    total = squares(values)
    return float(between / total) if total else math.nan


def _by_hour(
    measure: str,
    family: str,
    told: dict[tuple[int, int], np.ndarray | None],
    unit: str,
) -> list[Row]:
    """Return what the models say of each hour, by seed and over the seeds.

    Each seed counts by the mean of its models. None of a family whose models say
    nothing of it.
    """
    seeds = dict.fromkeys(
        seed for (seed, _), found in told.items() if found is not None
    )
    if not seeds:
        return []
    means = {
        seed: np.mean(
            [
                found
                for (one, _), found in told.items()
                if one == seed and found is not None
            ],
            axis=0,
        )
        for seed in seeds
    }
    return [
        row(measure, family, float(value), unit, seed=seed, hour=hour)
        for seed, values in means.items()
        for hour, value in enumerate(values)
    ] + [
        row(measure, family, float(value), unit, hour=hour)
        for hour, value in enumerate(np.mean(list(means.values()), axis=0))
    ]


def _between_families(families: dict[str, dict[int, list[Summary]]]) -> list[Row]:
    """Return how far each pair of families agrees at each seed both have.

    `families` gives, by family, the models of each seed.
    """
    from xai_epf.passes.measures.seeds import common_seeds

    means = {family: seed_means.means(models) for family, models in families.items()}
    return [
        row(name, family, value, UNITLESS, other_family=other, seed=seed)
        for family, other in itertools.combinations(means, 2)
        for seed in common_seeds(families[family], families[other])
        for name, value in _agreements(
            _at(means[family], means[family], seed),
            _at(means[other], means[family], seed),
        ).items()
    ]


def _at(means: tuple[Means, Means], named: tuple[Means, Means], seed: int) -> _Said:
    """Return the means of a family at a seed, those of each name of `named`, in order.

    By name, because each family puts the groups in the order of its matrix.
    """
    shares, slopes = (
        np.array([found[name][seed] for name in names])
        for found, names in zip(means, named, strict=True)
    )
    return shares, slopes


def _agreements(first: _Said, second: _Said) -> dict[str, float]:
    """Return the five agreements of Krishna et al. (2024) of two families at a seed.

    `first` and `second` have the groups and the series in the same order. They are the
    correlation of the rankings and the agreement of the pairs over the shares, that of
    the top groups and that of their ranks, and that of the sign of the slopes.
    """
    from xai_epf.passes.measures.parameters import TOP

    (shares, slopes), (other_shares, other_slopes) = first, second
    order = np.argsort(-shares, kind="stable")
    other_order = np.argsort(-other_shares, kind="stable")
    return {
        "rank_correlation": float(scipy.rank_correlation(shares, other_shares)),
        "pairwise_rank_agreement": float(
            np.mean(
                [
                    np.sign(shares[i] - shares[j])
                    == np.sign(other_shares[i] - other_shares[j])
                    for i, j in _pairs(len(shares))
                ]
            )
        ),
        "feature_agreement": len(set(order[:TOP]) & set(other_order[:TOP])) / TOP,
        "rank_agreement": float(np.mean(order[:TOP] == other_order[:TOP])),
        "sign_agreement": float(np.mean(np.sign(slopes) == np.sign(other_slopes))),
    }
