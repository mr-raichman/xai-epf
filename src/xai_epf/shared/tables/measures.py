"""What Part II's measures read of an explained fitted model, from its contributions."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from xai_epf.shared.shared.saved_explanations.contributions import contributions

# The hours 22 to 24 of the day before's price, 21 to 23 counted from 0: the evening
# that Uniejewski et al. (2016) find chosen more than the hour itself.
_LATE_HOURS = [21, 22, 23]


def _importances(
    values: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    """Return each column's importance and each group's, its share of the total.

    It is the mean of the absolute value of the contributions, as a share of the total
    as Pesenti and O'Sullivan (2026) give it, so that that of a column and that of a
    group read alike. That of a group sums the contributions of its columns before
    taking it, as Pesenti and O'Sullivan (2025).
    """
    from xai_epf.shared.shared.saved_explanations.group_contributions import of_group

    by_column = np.abs(values).mean(axis=0)
    names = list(dict.fromkeys(groups))
    by_group = np.array(
        [np.abs(of_group(values, groups, name)).mean() for name in names]
    )
    return by_column / by_column.sum(), dict(
        zip(names, by_group / by_group.sum(), strict=True)
    )


def _slope(model: Mapping[str, np.ndarray], values: np.ndarray, name: str) -> float:
    """Return the slope per GW of the contribution of group `name` against its value."""
    from xai_epf.shared.shared.saved_explanations.contribution_line import line

    return line(model, values, name)[0]


def _strengths(model: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Return each group's strength with each series that has an interactions panel.

    Of each series, the mean of the absolute value of its interactions with each other
    group, those the figure draws.
    """
    from xai_epf.shared.shared.saved_explanations.interactions import interactions

    return {
        name: {
            other: float(np.abs(values).mean())
            for other, values in by_other.items()
            if other != name
        }
        for name, by_other in interactions(model).items()
    }


def _evening(
    model: Mapping[str, np.ndarray], values: np.ndarray, name: str
) -> dict[str, np.ndarray]:
    """Return the mean absolute contribution of the day before's price, at each hour.

    `values` are the contributions of a model that reads its 24 hours, in the group
    `name`. At each predicted hour, that of the same hour, `own_hour`, and the mean of
    those of `_LATE_HOURS`, `late_evening`.
    """
    from xai_epf.shared.shared.saved_explanations.group_members import members

    price = members(model, name)
    # At each predicted hour, of each hour of the price.
    heat = np.array(
        [np.abs(rows[:, price]).mean(axis=0) for rows in _by_predicted_hour(values)]
    )
    return {
        "own_hour": np.diag(heat),
        "late_evening": heat[:, _LATE_HOURS].mean(axis=1),
    }


def _by_predicted_hour(values: np.ndarray) -> list[np.ndarray]:
    """Return the rows of `values` of each predicted hour, from the first."""
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from xai_epf.shared.calendar.row_hours import row_hours

    hours = row_hours(len(values) // HOURS_PER_DAY)
    return [values[hours == hour] for hour in range(HOURS_PER_DAY)]


def summarised(
    model: Mapping[str, np.ndarray], *, selection: bool
) -> dict[str, Any] | None:
    """Return what the measures read of an open fitted model.

    `None` if it has no contribution. Otherwise, the share of each group in the
    importance, `shares`, in the order of `ordered`; the slope per GW of each group with
    a panel, `slopes`; and the unit of the contributions, `unit`. With `selection`, the
    columns, `columns`, and whether the contributions of each one at each predicted hour
    are not all zero, `selected`, `(24, columns)`. Of a file with interactions,
    `strengths`, `partners`. The mean absolute contribution of each group, `magnitudes`,
    and that of each row, `rows`, `(rows, groups)`. With the 24 hours of the day
    before's price, its mean absolute contribution at each predicted hour, at the same
    hour, `own_hour`, and on average at those of `_LATE_HOURS`, `late_evening`.
    """
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from xai_epf.shared.information_sets import information, series_column
    from xai_epf.shared.shared.dependence_groups import present
    from xai_epf.shared.shared.saved_explanations.contribution_unit import unit
    from xai_epf.shared.shared.saved_explanations.group_contributions import by_group

    values = contributions(model)
    if not np.any(values):
        return None
    groups = model["groups"]
    _, shares = _importances(values, groups)
    names, rows = by_group(values, groups)
    found = {
        "shares": {name: float(shares[name]) for name in names},
        "slopes": {name: _slope(model, values, name) for name in present(model)},
        "unit": unit(model),
        "magnitudes": dict(zip(names, np.abs(rows).mean(axis=0).tolist(), strict=True)),
        "rows": rows,
    }
    price = series_column.column(information.PRICE, 1)
    if np.sum(groups == price) == HOURS_PER_DAY:
        found |= _evening(model, values, price)
    if selection:
        found["columns"] = model["columns"].tolist()
        found["selected"] = np.array(
            [np.any(one != 0, axis=0) for one in _by_predicted_hour(values)]
        )
    if "interactions" in model:
        found["partners"] = _strengths(model)
    return found


def counter_share(model: Mapping[str, np.ndarray], counter: str) -> float:
    """Return the share of column `counter` in the importance of a model's columns."""
    by_column, _ = _importances(contributions(model), model["groups"])
    return float(by_column[list(model["columns"]).index(counter)])
