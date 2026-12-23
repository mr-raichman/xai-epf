"""What Part II's measures read of an explained fitted model, from its contributions."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from epf.shared.groups.group_order import ordered
from epf.shared.information_sets import information, series_column
from epf.shared.shared.dependence_groups import present
from epf.shared.shared.saved_explanations.contributions import contributions
from epf.shared.shared.saved_explanations.group_members import members

# The group of the day before's price, and its hours 22 to 24, 21 to 23 counted from
# 0: the evening that Uniejewski et al. (2016) find chosen more than the hour itself.
_PRICE = series_column.column(information.PRICE, 1)
_LATE_HOURS = [21, 22, 23]


def _importances(values, groups):
    """Return each column's importance and each group's, its share of the total.

    It is the mean of the absolute value of the contributions, as a share of the total
    as Pesenti and O'Sullivan (2026) give it, so that that of a column and that of a
    group read alike. That of a group sums the contributions of its columns before
    taking it, as Pesenti and O'Sullivan (2025). It is computed in `float64`.
    """
    values = np.asarray(values, dtype=np.float64)
    by_column = np.abs(values).mean(axis=0)
    names = list(dict.fromkeys(groups))
    by_group = np.array(
        [np.abs(values[:, groups == name].sum(axis=1)).mean() for name in names]
    )
    return by_column / by_column.sum(), dict(
        zip(names, by_group / by_group.sum(), strict=True)
    )


def _slope(model, values, name):
    """Return the slope per GW of the contribution of group `name` against its value."""
    from epf.shared.shared.saved_explanations.contribution_line import line

    return line(model, values, name)[0]


def _strengths(model):
    """Return each group's strength with each series that has an interactions panel.

    Of each series, the mean of the absolute value of the sum of the interactions of the
    columns of each other group with its own, doubled, as the figure draws it: SHAP
    splits that of a pair in equal parts between its two columns.
    """
    groups = model["groups"]
    interactions = np.asarray(model["interactions"], dtype=np.float64)
    found = {}
    for name in present(model):
        (j,) = members(model, name)
        found[name] = {
            other: float(
                np.abs(2 * interactions[:, j, groups == other].sum(axis=1)).mean()
            )
            for other in ordered(dict.fromkeys(groups))
            if other != name
        }
    return found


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
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    values = contributions(model)
    if not np.any(values):
        return None
    groups = model["groups"]
    _, shares = _importances(values, groups)
    names = ordered(shares)
    every = np.asarray(values, dtype=np.float64)
    rows = np.stack([every[:, groups == name].sum(axis=1) for name in names], axis=1)
    found = {
        "shares": {name: float(shares[name]) for name in names},
        "slopes": {name: _slope(model, values, name) for name in present(model)},
        "unit": str(model["unit"]),
        "magnitudes": dict(zip(names, np.abs(rows).mean(axis=0).tolist(), strict=True)),
        "rows": rows,
    }
    if np.sum(groups == _PRICE) == HOURS_PER_DAY:
        hours = np.arange(len(every)) % HOURS_PER_DAY
        # At each predicted hour, of each hour of the price.
        heat = np.array(
            [
                np.abs(every[hours == hour][:, members(model, _PRICE)]).mean(axis=0)
                for hour in range(HOURS_PER_DAY)
            ]
        )
        found["own_hour"] = np.diag(heat)
        found["late_evening"] = heat[:, _LATE_HOURS].mean(axis=1)
    if selection:
        hours = np.tile(np.arange(HOURS_PER_DAY), len(values) // HOURS_PER_DAY)
        found["columns"] = [str(column) for column in model["columns"]]
        found["selected"] = np.array(
            [
                np.any(values[hours == hour] != 0, axis=0)
                for hour in range(HOURS_PER_DAY)
            ]
        )
    if "interactions" in model:
        found["partners"] = _strengths(model)
    return found


def counter_share(model, counter):
    """Return the share of column `counter` in the importance of a model's columns."""
    by_column, _ = _importances(contributions(model), model["groups"])
    return float(by_column[list(model["columns"]).index(counter)])
