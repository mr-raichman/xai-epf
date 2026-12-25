"""The main measures of Part II, from what each explained fitted model summarises.

Each seed counts once, by the mean of its configurations, all alike.
"""

from typing import Any

import numpy as np

from xai_epf.shared.tables.rows import Row, row
from xai_epf.shared.units import UNITLESS


def part_ii_main(
    models: dict[str, dict[tuple[int, int], dict[str, Any] | None]],
    roles: dict[str, dict[str, Any]],
) -> list[Row]:
    """Return the rows of the main measures of Part II.

    `models` gives, by interpreted family, in the families' order, and by
    `(seed, configuration)`, what `summarised` returns of it, or `None`; `roles`, the
    record of each family. The value of a seed is the mean of its models that have some
    contribution; a seed with none has none, stays out of the means and goes against
    each finding of the family, like a seed that does not show it: a slope of 0 or two
    tied groups.
    """
    return [
        one
        for family, fits in models.items()
        for one in _explained(family, fits, roles[family]) + _silent(family, fits)
    ]


def _silent(
    family: str, fits: dict[tuple[int, int], dict[str, Any] | None]
) -> list[Row]:
    """Return, of each seed of a family, how many models have no contribution."""
    return [
        row(
            "models_without_contribution",
            family,
            sum(found is None for (one, _), found in fits.items() if one == seed),
            UNITLESS,
            seed=seed,
        )
        for seed in sorted({seed for seed, _ in fits})
    ]


def _explained(
    family: str,
    fits: dict[tuple[int, int], dict[str, Any] | None],
    record: dict[str, Any],
) -> list[Row]:
    """Return the rows of a family's models with some contribution, `record` its record.

    None if no model has any.
    """
    import itertools

    from xai_epf.shared.tables import seed_models

    kept = seed_models.by_seed(fits)
    if not kept:
        return []
    count = len({seed for seed, _ in fits})
    first = next(iter(kept.values()))[0]
    shares = seed_models.seed_means(kept, "shares")
    slopes = seed_models.seed_means(kept, "slopes")
    best = {seed: fits.get((seed, 0)) for seed in kept}
    partners = {
        seed: found["partners"]
        for seed, found in best.items()
        if found and "partners" in found
    }
    return (
        _named("share", family, shares, UNITLESS)
        + _named("slope", family, slopes, f"{first['unit']} per GW")
        + [
            one
            for name, values in slopes.items()
            for one in _sign(family, name, list(values.values()), count)
        ]
        + [
            _order_against(family, one, other, shares, count)
            for one, other in itertools.combinations(shares, 2)
        ]
        + _partners(family, partners, first["unit"])
        + (_selection(family, kept) if record.get("selection") else [])
    )


def _named(
    measure: str, family: str, found: dict[str, dict[int, float]], unit: str
) -> list[Row]:
    """Return the rows of a measure of each name, each seed's and those over them.

    `found` gives, by name, the value of each seed.
    """
    from xai_epf.shared.tables.rows import over_seeds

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
    """Return the rows of the strength of each group with each series of a family.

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

    `found` gives, of each seed, the strength of each group, and the top are the
    `PARTNERS` strongest.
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
    """Return the `PARTNERS` groups of the most strength, from the strongest."""
    from xai_epf.shared.shared.interaction_partners import PARTNERS

    return sorted(by_group, key=lambda group: -by_group[group])[:PARTNERS]


def _selection(family: str, kept: dict[int, list[dict[str, Any]]]) -> list[Row]:
    """Return the share of the models that select each column, at each hour and at all.

    As Uniejewski et al. (2016) count a zero coefficient: that the contribution of the
    column at the hour be zero in all the rows. `kept` gives the models of each seed.
    """
    models = [one for found in kept.values() for one in found]
    selected = np.mean([one["selected"] for one in models], axis=0)
    columns = models[0]["columns"]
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
