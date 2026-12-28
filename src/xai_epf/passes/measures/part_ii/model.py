"""What the measures read of one explained fitted model."""

from collections.abc import Collection
from typing import NamedTuple

import numpy as np

from xai_epf.days import HOURS_PER_DAY


class Summary(NamedTuple):
    """What a model with some contribution says, in the `unit` of its contributions.

    Of each group, its share of the importance, `shares`, and its mean absolute
    contribution, `magnitudes`; of each series told against its value, its slope per GW,
    `slopes`; and the contribution of each group to each row, `rows`, `(rows, groups)`,
    gone once the models of the seed are compared. Of a model that reads the 24 hours of
    the day before's price, its mean absolute contribution at each predicted hour: at
    the same hour, `own_hour`, and on average at those of the evening, `late_evening`.
    Of a family that selects its columns, `columns`, and whether the contributions of
    each one at each predicted hour are not all zero, `selected`, `(24, columns)`. Of a
    model with interactions, the strength of each group with each series, `partners`.
    """

    shares: dict[str, float]
    slopes: dict[str, float]
    magnitudes: dict[str, float]
    unit: str
    rows: np.ndarray | None
    own_hour: np.ndarray | None = None
    late_evening: np.ndarray | None = None
    columns: list[str] | None = None
    selected: np.ndarray | None = None
    partners: dict[str, dict[str, float]] | None = None


def summary(
    inputs: np.ndarray,
    columns: np.ndarray,
    groups: np.ndarray,
    interactions: np.ndarray | None,
    unit: str,
    contributions: np.ndarray,
    at_the_hour: Collection[str],
    *,
    selection: bool,
) -> Summary | None:
    """Return what the measures read of a model, None of one with no contribution.

    `groups` is the group of each of the `columns` of `inputs`. The `contributions` are
    its own, `(rows, columns)`, in `unit`, and `at_the_hour` the groups read at the
    row's hour.
    """
    from xai_epf.columns import column
    from xai_epf.information import PRICE
    from xai_epf.passes.explanation import (
        by_group,
        by_pair,
        line,
        members,
        pairs,
        present,
    )

    if not np.any(contributions):
        return None
    names, rows = by_group(contributions, groups)
    shares = _shares(contributions, groups)
    price = members(columns, groups, column(PRICE, 1))
    own_hour, late_evening = _evening(contributions, price) or (None, None)
    return Summary(
        shares={name: shares[name] for name in names},
        slopes={
            name: line(*pairs(inputs, columns, groups, contributions, name))[0]
            for name in present(groups, at_the_hour)
        },
        magnitudes=dict(zip(names, np.abs(rows).mean(axis=0).tolist(), strict=True)),
        unit=unit,
        rows=rows,
        own_hour=own_hour,
        late_evening=late_evening,
        columns=columns.tolist() if selection else None,
        selected=_selected(contributions) if selection else None,
        partners=None
        if interactions is None
        else _strengths(by_pair(interactions, groups, at_the_hour)),
    )


def counter_share(
    columns: np.ndarray, contributions: np.ndarray, counter: str
) -> float:
    """Return the share of the column `counter` in the importance of all of them."""
    importances = np.abs(contributions).mean(axis=0)
    shares = importances / importances.sum()
    return float(shares[list(columns).index(counter)])


def _shares(contributions: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Return each group's share of the importance.

    The importance is the mean of the absolute value of the contributions, as a share of
    the total as Pesenti and O'Sullivan (2026) give it, so that that of a column and
    that of a group read alike. That of a group sums the contributions of its columns
    before taking it, as Pesenti and O'Sullivan (2025).
    """
    from xai_epf.passes.explanation import of_group

    # In the order of the matrix, by which the total is summed to its last digit.
    names = list(dict.fromkeys(groups))
    importances = np.array(
        [np.abs(of_group(contributions, groups, name)).mean() for name in names]
    )
    shares = importances / importances.sum()
    return dict(zip(map(str, names), shares.tolist(), strict=True))


def _strengths(
    interactions: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, float]]:
    """Return each group's strength with each series.

    Of each series, the mean of the absolute value of its `interactions` with each other
    group.
    """
    return {
        name: {
            other: float(np.abs(values).mean())
            for other, values in by_other.items()
            if other != name
        }
        for name, by_other in interactions.items()
    }


def _evening(
    contributions: np.ndarray, price: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the mean absolute contribution of the day before's price, at each hour.

    `price` are the places of its columns, in the order of the hours. At each predicted
    hour, that of the same hour, and the mean of those of the evening; None of a model
    that does not read its 24 hours.
    """
    from xai_epf.passes.measures.parameters import LATE_HOURS

    if len(price) != HOURS_PER_DAY:
        return None
    # At each predicted hour, of each hour of the price.
    heat = np.array(
        [
            np.abs(rows[:, price]).mean(axis=0)
            for rows in _by_predicted_hour(contributions)
        ]
    )
    return np.diag(heat), heat[:, LATE_HOURS].mean(axis=1)


def _selected(contributions: np.ndarray) -> np.ndarray:
    return np.array(
        [np.any(rows != 0, axis=0) for rows in _by_predicted_hour(contributions)]
    )


def _by_predicted_hour(contributions: np.ndarray) -> list[np.ndarray]:
    from xai_epf.days import row_hours

    hours = row_hours(len(contributions) // HOURS_PER_DAY)
    return [contributions[hours == hour] for hour in range(HOURS_PER_DAY)]
