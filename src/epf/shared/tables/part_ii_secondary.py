"""The secondary measures of Part II: how stable the explanations are, how far they agree.

Among the models of a family, between its seeds and between families.
"""

import itertools
import math

import numpy as np

# The top groups that two agreements of Krishna et al. (2024) compare.
_TOP = 3


def part_ii_secondary(models, stabilities, counters):
    """Return the rows of the secondary measures of Part II.

    `models` is as in `part_ii_main`, without the rows of each model; `stabilities`
    gives, by family and seed, the deviation and the magnitude of each group; and
    `counters`, by family and `(seed, configuration)`, the day counter's share of each
    fitted model of the family that has one. A model with no contribution does not
    enter. The stability index averages the seeds with two models or more, and a group
    that no model reads has none; two groups tied in a model count there as a change of
    order in the flip rate.
    """
    import collections

    from epf.shared.units import UNITLESS
    from epf.shared.shared.spearman_pairs import spearman_pairs

    rows = []

    def add(measure, family, value, unit=UNITLESS, **keys):
        rows.append(
            {"measure": measure, "family": family, **keys, "value": value, "unit": unit}
        )

    means = {}
    for family, fits in models.items():
        kept = {key: found for key, found in fits.items() if found}
        if not kept:
            continue
        first = next(iter(kept.values()))
        unit = first["unit"]
        for (seed, rank), found in kept.items():
            for name, value in found["shares"].items():
                add("model_share", family, value, seed=seed, rank=rank, subject=name)
        for (seed, rank), found in kept.items():
            for name, value in found["slopes"].items():
                add(
                    "model_slope",
                    family,
                    value,
                    f"{unit} per GW",
                    seed=seed,
                    rank=rank,
                    subject=name,
                )
        # Caraker et al. (2026b); a single model makes no pair.
        pairs = spearman_pairs(
            np.array([list(found["shares"].values()) for found in kept.values()])
        )
        add("spearman_mean", family, float(np.mean(pairs)) if len(pairs) else math.nan)
        orders = collections.Counter(_order(found["shares"]) for found in kept.values())
        for written, count in orders.most_common():
            add("group_order", family, count, subject=written)
        by_seed = stabilities[family]
        for name in first["shares"]:
            deviations = [found[name][0] for found in by_seed.values()]
            consensus = float(np.mean([found[name][1] for found in by_seed.values()]))
            present_deviations = [one for one in deviations if not np.isnan(one)]
            # A group that no model reads, like one the elastic net leaves at zero
            # everywhere, has no importance to divide by.
            index = (
                float(np.mean(present_deviations)) / consensus
                if present_deviations and consensus
                else math.nan
            )
            add("stability_index", family, index, subject=name)
            add("consensus_importance", family, consensus, unit, subject=name)
        # Caraker et al. (2026a): the sign of the difference of magnitude of each model,
        # against that of the mean.
        table = np.array(
            [list(found["magnitudes"].values()) for found in kept.values()]
        )
        gaps = table[:, :, None] - table[:, None, :]
        flips = (np.sign(gaps) != np.sign(gaps.mean(axis=0))).mean(axis=0)
        names = list(first["magnitudes"])
        for i, j in itertools.combinations(range(len(names)), 2):
            add(
                "flip_rate",
                family,
                float(flips[i, j]),
                subject=names[i],
                other_subject=names[j],
            )
        seeds = [seed for seed, _ in kept]
        for kind, measure in (
            ("shares", "between_seeds_share"),
            ("slopes", "between_seeds_slope"),
        ):
            for name in first[kind]:
                values = [found[kind][name] for found in kept.values()]
                add(measure, family, _between_seeds(values, seeds), subject=name)
        means[family] = {
            seed: {
                kind: {
                    name: float(
                        np.mean(
                            [
                                found[kind][name]
                                for (one, _), found in kept.items()
                                if one == seed
                            ]
                        )
                    )
                    for name in first[kind]
                }
                for kind in ("shares", "slopes")
            }
            for seed in dict.fromkeys(seeds)
        }
        if "own_hour" in first:
            by_hour = {
                kind: {
                    seed: np.mean(
                        [
                            found[kind]
                            for (one, _), found in kept.items()
                            if one == seed
                        ],
                        axis=0,
                    )
                    for seed in dict.fromkeys(seeds)
                }
                for kind in ("own_hour", "late_evening")
            }
            for kind, found in by_hour.items():
                for seed, values in found.items():
                    for hour, value in enumerate(values):
                        add(kind, family, float(value), unit, seed=seed, hour=hour)
                for hour, value in enumerate(np.mean(list(found.values()), axis=0)):
                    add(kind, family, float(value), unit, hour=hour)
    for family, other in itertools.combinations(means, 2):
        for seed in means[family].keys() & means[other].keys():
            # By name, in the order of `family`: each family puts the groups in the
            # order of its matrix.
            names = {
                kind: list(means[family][seed][kind]) for kind in means[family][seed]
            }
            found = _agreements(
                *(
                    tuple(
                        np.array([means[one][seed][kind][name] for name in names[kind]])
                        for kind in ("shares", "slopes")
                    )
                    for one in (family, other)
                )
            )
            for name, value in found.items():
                add(name, family, value, other_family=other, seed=seed)
    for family, shares in counters.items():
        for (seed, rank), value in shares.items():
            add("counter_share", family, value, seed=seed, rank=rank)
    return rows


def _order(shares):
    """Return the order of the groups by their share, `a > b`, and `a = b` if equal."""
    names = sorted(shares, key=lambda name: -shares[name])
    written = names[0]
    for before, name in itertools.pairwise(names):
        written += f" {'=' if shares[before] == shares[name] else '>'} {name}"
    return written


def _between_seeds(values, seeds):
    """Return the share of the sum of squares of some values that is between seeds.

    The rest is within each seed, among its configurations. Values all equal return NaN.
    """
    values, seeds = np.asarray(values, dtype=np.float64), np.asarray(seeds)
    centre = values.mean()
    between = sum(
        (seeds == seed).sum() * (values[seeds == seed].mean() - centre) ** 2
        for seed in np.unique(seeds)
    )
    total = ((values - centre) ** 2).sum()
    # Values all equal, like the slope of a series that no model reads, have no
    # dispersion that can be split.
    return float(between / total) if total else math.nan


def _agreements(first, second):
    """Return the five agreements of Krishna et al. (2024) between two families at a seed.

    Each one is `(shares, slopes)`, the means of the seed in the same order of groups
    and of series: the correlation of the rankings and the agreement of the pairs over
    the shares, that of the top `_TOP` and that of their ranks, and that of the sign of
    the slopes.
    """
    from epf.outside import scipy

    (shares, slopes), (other_shares, other_slopes) = first, second
    order = np.argsort(-shares, kind="stable")
    other_order = np.argsort(-other_shares, kind="stable")
    pairs = list(itertools.combinations(range(len(shares)), 2))
    return {
        "rank_correlation": float(scipy.rank_correlation(shares, other_shares)),
        "pairwise_rank_agreement": float(
            np.mean(
                [
                    np.sign(shares[i] - shares[j])
                    == np.sign(other_shares[i] - other_shares[j])
                    for i, j in pairs
                ]
            )
        ),
        "feature_agreement": len(set(order[:_TOP]) & set(other_order[:_TOP])) / _TOP,
        "rank_agreement": float(np.mean(order[:_TOP] == other_order[:_TOP])),
        "sign_agreement": float(np.mean(np.sign(slopes) == np.sign(other_slopes))),
    }
