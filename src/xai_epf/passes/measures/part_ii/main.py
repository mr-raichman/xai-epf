"""The main measures: shares, slopes, their signs and orders, partners and selection."""

import numpy as np

from xai_epf.passes.measures.part_ii.model import Summary
from xai_epf.passes.measures.table import Row, row
from xai_epf.units import UNITLESS


def rows(
    summaries: dict[str, dict[tuple[int, int], Summary | None]],
) -> list[Row]:
    """Return the main measures of Part II, `summaries` by family and by seed and rank.

    The value of a seed is the mean of its models that have some contribution; a seed
    with none has none, stays out of the means and goes against each finding of the
    family, like a seed that does not show it: a slope of 0 or two tied groups.
    """
    return [
        one
        for family, models in summaries.items()
        for one in _explained(family, models) + _silent(family, models)
    ]


def _silent(family: str, models: dict[tuple[int, int], Summary | None]) -> list[Row]:
    return [
        row(
            "models_without_contribution",
            family,
            sum(found is None for (one, _), found in models.items() if one == seed),
            UNITLESS,
            seed=seed,
        )
        for seed in sorted({seed for seed, _ in models})
    ]


def _explained(family: str, models: dict[tuple[int, int], Summary | None]) -> list[Row]:
    """Return the measures of the models with some contribution, if any has it."""
    import itertools

    from xai_epf.passes.measures.part_ii import seed_means

    kept = seed_means.by_seed(models)
    if not kept:
        return []
    count = len({seed for seed, _ in models})
    explained = [one for found in kept.values() for one in found]
    unit = explained[0].unit
    shares, slopes = seed_means.means(kept)
    best = {seed: models.get((seed, 0)) for seed in kept}
    partners = {
        seed: found.partners
        for seed, found in best.items()
        if found and found.partners is not None
    }
    return (
        _named("share", family, shares, UNITLESS)
        + _named("slope", family, slopes, f"{unit} per GW")
        + [
            one
            for name, values in slopes.items()
            for one in _sign(family, name, list(values.values()), count)
        ]
        + [
            _order_against(family, one, other, shares, count)
            for one, other in itertools.combinations(shares, 2)
        ]
        + _partners(family, partners, unit)
        + _selection(family, explained)
    )


def _named(
    measure: str, family: str, found: dict[str, dict[int, float]], unit: str
) -> list[Row]:
    """Return a measure of each name at each seed, and over them.

    `found` gives, by name, the value of each seed.
    """
    from xai_epf.passes.measures.seeds import over_seeds

    return [
        one
        for name, values in found.items()
        for one in [
            row(measure, family, value, unit, seed=seed, subject=name)
            for seed, value in values.items()
        ]
        + over_seeds(measure, family, list(values.values()), unit, subject=name)
    ]


def _sign(family: str, name: str, values: list[float], count: int) -> list[Row]:
    """Return the sign of the mean slope of a series, and the seeds that go against it.

    `values` are the slopes of the seeds that have one, of the `count` there are.
    """
    sign = int(np.sign(np.mean(values)))
    shown = sum(sign != 0 and np.sign(value) == sign for value in values)
    return [
        row("sign", family, sign, UNITLESS, subject=name),
        row("sign_against", family, count - shown, UNITLESS, subject=name),
    ]


def _order_against(
    family: str, one: str, other: str, shares: dict[str, dict[int, float]], count: int
) -> Row:
    """Return how many of the `count` seeds go against the order of two groups.

    The order is that of the means of their `shares`, the first above when tied, which
    every seed goes against.
    """
    first, second = (np.mean(list(shares[name].values())) for name in (one, other))
    higher, lower = (other, one) if second > first else (one, other)
    shown = 0
    if first != second:
        shown = sum(
            above > below
            for above, below in zip(
                shares[higher].values(), shares[lower].values(), strict=True
            )
        )
    return row(
        "order_against",
        family,
        count - shown,
        UNITLESS,
        subject=higher,
        other_subject=lower,
    )


def _partners(
    family: str, partners: dict[int, dict[str, dict[str, float]]], unit: str
) -> list[Row]:
    """Return the strength of each group with each series, at each seed and over them.

    `partners` gives it by seed, that of its best configuration, by series and by group,
    in `unit`.
    """
    names = dict.fromkeys(name for found in partners.values() for name in found)
    return [
        row(
            "partner_strength",
            family,
            value,
            unit,
            seed=seed,
            rank=0,
            subject=name,
            other_subject=group,
        )
        for seed, found in partners.items()
        for name, by_group in found.items()
        for group, value in by_group.items()
    ] + [
        one
        for name in names
        for one in _over_partners(
            family,
            name,
            [found[name] for found in partners.values() if name in found],
            unit,
        )
    ]


def _over_partners(
    family: str, name: str, found: list[dict[str, float]], unit: str
) -> list[Row]:
    """Return, of each group, its mean strength with a series and the seeds it is top.

    `found` gives, of each seed, the strength of each group.
    """
    top = [_strongest(by_group) for by_group in found]
    return [
        row(measure, family, value, told_in, rank=0, subject=name, other_subject=group)
        for group in found[0]
        for measure, value, told_in in (
            (
                "partner_strength_mean",
                float(np.mean([by_group[group] for by_group in found])),
                unit,
            ),
            ("partner_seeds", sum(group in one for one in top), UNITLESS),
        )
    ]


def _strongest(by_group: dict[str, float]) -> list[str]:
    from xai_epf.passes.measures.parameters import PARTNERS

    return sorted(by_group, key=lambda group: -by_group[group])[:PARTNERS]


def _selection(family: str, models: list[Summary]) -> list[Row]:
    """Return the share of the models that select each column, at each hour and at all.

    As Uniejewski et al. (2016) count a zero coefficient: that the contribution of the
    column at the hour be zero in all the rows. None of a family that selects none.
    """
    columns = models[0].columns
    if columns is None:
        return []
    selected = np.mean(
        [one.selected for one in models if one.selected is not None], axis=0
    )
    return [
        row(
            "selection",
            family,
            float(selected[hour, number]),
            UNITLESS,
            subject=column,
            hour=hour,
        )
        for number, column in enumerate(columns)
        for hour in range(len(selected))
    ] + [
        row(
            "selection",
            family,
            float(selected[:, number].mean()),
            UNITLESS,
            subject=column,
        )
        for number, column in enumerate(columns)
    ]
