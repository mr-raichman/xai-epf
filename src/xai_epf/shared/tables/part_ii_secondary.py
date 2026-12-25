"""Part II's secondary measures: how stable the explanations are, how far they agree.

Among the models of a family, between its seeds and between families.
"""

import itertools
import math
from typing import Any

import numpy as np

from xai_epf.shared.tables import seed_models
from xai_epf.shared.tables.rows import Row, row
from xai_epf.shared.units import UNITLESS

# The top groups that two agreements of Krishna et al. (2024) compare.
_TOP = 3


def part_ii_secondary(
    models: dict[str, dict[tuple[int, int], dict[str, Any] | None]],
    stabilities: dict[str, dict[int, dict[str, tuple[float, float]]]],
    counters: dict[str, dict[tuple[int, int], float]],
) -> list[Row]:
    """Return the rows of the secondary measures of Part II.

    `models` is as in `part_ii_main`, without the rows of each model; `stabilities`
    gives, by family and seed, the deviation and the magnitude of each group; and
    `counters`, by family and `(seed, configuration)`, the day counter's share of each
    fitted model of the family that has one. A model with no contribution does not
    enter. The stability index averages the seeds with two models or more, and a group
    that no model reads has none; two groups tied in a model count there as a change of
    order in the flip rate.
    """
    kept = {
        family: {key: found for key, found in fits.items() if found}
        for family, fits in models.items()
    }
    explained = [family for family in kept if kept[family]]
    seeds = {family: seed_models.by_seed(models[family]) for family in explained}
    return (
        [
            one
            for family in explained
            for one in _of_family(
                family, kept[family], seeds[family], stabilities[family]
            )
        ]
        + _between_families(seeds)
        + [
            row("counter_share", family, value, UNITLESS, seed=seed, rank=rank)
            for family, shares in counters.items()
            for (seed, rank), value in shares.items()
        ]
    )


def _of_family(
    family: str,
    kept: dict[tuple[int, int], dict[str, Any]],
    seeds: dict[int, list[dict[str, Any]]],
    stabilities: dict[int, dict[str, tuple[float, float]]],
) -> list[Row]:
    """Return the rows of a family's models with some contribution, `kept`.

    `seeds` gives them seed by seed, and `stabilities`, by seed, the deviation and the
    magnitude of each group.
    """
    first = next(iter(kept.values()))
    unit = first["unit"]
    return (
        _of_models("model_share", family, "shares", kept, UNITLESS)
        + _of_models("model_slope", family, "slopes", kept, f"{unit} per GW")
        + _orders(family, [found["shares"] for found in kept.values()])
        + [
            one
            for name in first["shares"]
            for one in _stability_index(
                family, name, [found[name] for found in stabilities.values()], unit
            )
        ]
        + _flips(family, [found["magnitudes"] for found in kept.values()])
        + _between("between_seeds_share", family, "shares", kept)
        + _between("between_seeds_slope", family, "slopes", kept)
        + [
            one
            for kind in ("own_hour", "late_evening")
            if kind in first
            for one in _by_hour(kind, family, seeds, unit)
        ]
    )


def _of_models(
    measure: str,
    family: str,
    kind: str,
    kept: dict[tuple[int, int], dict[str, Any]],
    unit: str,
) -> list[Row]:
    """Return the rows of what each fitted model says of each name, its `kind`."""
    return [
        row(measure, family, value, unit, seed=seed, rank=rank, subject=name)
        for (seed, rank), found in kept.items()
        for name, value in found[kind].items()
    ]


def _orders(family: str, shares: list[dict[str, float]]) -> list[Row]:
    """Return how alike the models of a family rank the groups, by the `shares` of each.

    The mean correlation of each pair of models, of Caraker et al. (2026b), which a
    single model does not make, and how many models have each order.
    """
    import collections

    from xai_epf.shared.shared.spearman_pairs import spearman_pairs

    pairs = spearman_pairs(np.array([list(one.values()) for one in shares]))
    alike = float(np.mean(pairs)) if len(pairs) else math.nan
    orders = collections.Counter(map(_order, shares))
    return [row("spearman_mean", family, alike, UNITLESS)] + [
        row("group_order", family, count, UNITLESS, subject=written)
        for written, count in orders.most_common()
    ]


def _stability_index(
    family: str, name: str, found: list[tuple[float, float]], unit: str
) -> list[Row]:
    """Return the stability index and the consensus importance of a group.

    `found` gives, of each seed, the deviation and the magnitude of the group, which is
    in `unit`.
    """
    consensus = float(np.mean([magnitude for _, magnitude in found]))
    present = [deviation for deviation, _ in found if not np.isnan(deviation)]
    # A group that no model reads, like one the elastic net leaves at zero everywhere,
    # has no importance to divide by.
    index = float(np.mean(present)) / consensus if present and consensus else math.nan
    return [
        row("stability_index", family, index, UNITLESS, subject=name),
        row("consensus_importance", family, consensus, unit, subject=name),
    ]


def _pairs(count: int) -> list[tuple[int, int]]:
    """Return each pair of positions among `count`, the first before the second."""
    return list(itertools.combinations(range(count), 2))


def _flips(family: str, magnitudes: list[dict[str, float]]) -> list[Row]:
    """Return the share of the models that change the order of each pair of groups.

    As Caraker et al. (2026a): the sign of the difference of magnitude of each model,
    against that of the mean. `magnitudes` gives, of each model, that of each group.
    """
    table = np.array([list(one.values()) for one in magnitudes])
    gaps = table[:, :, None] - table[:, None, :]
    flips = (np.sign(gaps) != np.sign(gaps.mean(axis=0))).mean(axis=0)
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


def _between(
    measure: str, family: str, kind: str, kept: dict[tuple[int, int], dict[str, Any]]
) -> list[Row]:
    """Return the rows of `_between_seeds` of what the models say of each name."""
    first = next(iter(kept.values()))
    seeds = np.array([seed for seed, _ in kept])
    return [
        row(
            measure,
            family,
            _between_seeds(
                np.array([found[kind][name] for found in kept.values()]), seeds
            ),
            UNITLESS,
            subject=name,
        )
        for name in first[kind]
    ]


def _by_hour(
    kind: str, family: str, seeds: dict[int, list[dict[str, Any]]], unit: str
) -> list[Row]:
    """Return the rows of what the models say of each hour, by seed and over the seeds.

    `seeds` gives the models of each seed, and each seed counts by their mean.
    """
    means = {
        seed: np.mean([found[kind] for found in models], axis=0)
        for seed, models in seeds.items()
    }
    return [
        row(kind, family, float(value), unit, seed=seed, hour=hour)
        for seed, values in means.items()
        for hour, value in enumerate(values)
    ] + [
        row(kind, family, float(value), unit, hour=hour)
        for hour, value in enumerate(np.mean(list(means.values()), axis=0))
    ]


def _between_families(
    seeds: dict[str, dict[int, list[dict[str, Any]]]],
) -> list[Row]:
    """Return the rows of `_agreements` of each pair of families at each common seed.

    `seeds` gives, by family, the models of each seed.
    """
    from xai_epf.shared.tables.common_seeds import common_seeds

    means = {
        family: [seed_models.seed_means(models, kind) for kind in ("shares", "slopes")]
        for family, models in seeds.items()
    }
    return [
        row(name, family, value, UNITLESS, other_family=other, seed=seed)
        for family, other in itertools.combinations(means, 2)
        for seed in common_seeds(seeds[family], seeds[other])
        for name, value in _agreements(
            _at(means[family], means[family], seed),
            _at(means[other], means[family], seed),
        ).items()
    ]


def _at(
    means: list[dict[str, dict[int, float]]],
    named: list[dict[str, dict[int, float]]],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the means of a family at a seed, those of each name of `named`, in order.

    By name, because each family puts the groups in the order of its matrix.
    """
    shares, slopes = (
        np.array([found[name][seed] for name in names])
        for found, names in zip(means, named, strict=True)
    )
    return shares, slopes


def _order(shares: dict[str, float]) -> str:
    """Return the order of the groups by their share, `a > b`, and `a = b` if equal."""
    names = sorted(shares, key=lambda name: -shares[name])
    written = names[0]
    for before, name in itertools.pairwise(names):
        written += f" {'=' if shares[before] == shares[name] else '>'} {name}"
    return written


def _between_seeds(values: np.ndarray, seeds: np.ndarray) -> float:
    """Return the share of the sum of squares of some values that is between seeds.

    The rest is within each seed, among its configurations. Values all equal return NaN.
    """
    from xai_epf.shared.accuracy import squares

    centre = values.mean()
    between = sum(
        (seeds == seed).sum() * (values[seeds == seed].mean() - centre) ** 2
        for seed in np.unique(seeds)
    )
    total = squares(values)
    # Values all equal, like the slope of a series that no model reads, have no
    # dispersion that can be split.
    return float(between / total) if total else math.nan


def _agreements(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]
) -> dict[str, float]:
    """Return the five agreements of Krishna et al. (2024) of two families at a seed.

    Each one is `(shares, slopes)`, the means of the seed in the same order of groups
    and of series: the correlation of the rankings and the agreement of the pairs over
    the shares, that of the top `_TOP` and that of their ranks, and that of the sign of
    the slopes.
    """
    from xai_epf.outside import scipy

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
        "feature_agreement": len(set(order[:_TOP]) & set(other_order[:_TOP])) / _TOP,
        "rank_agreement": float(np.mean(order[:_TOP] == other_order[:_TOP])),
        "sign_agreement": float(np.mean(np.sign(slopes) == np.sign(other_slopes))),
    }
