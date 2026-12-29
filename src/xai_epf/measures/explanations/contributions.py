"""How a saved explanation is read: by row, by group, and against a group's value.

A row is an hour of a day, also of a family that predicts whole days, and `groups` the
group of each column.
"""

from collections.abc import Collection, Iterable

import numpy as np

from xai_epf.inputs.columns import CALENDAR
from xai_epf.inputs.days import HOURS_PER_DAY

# In MW: the slopes are read per GW, as Trebbien et al. (2023) do.
PER_GW = 1000


def contributions(values: np.ndarray) -> np.ndarray:
    """`(rows, columns)`, of `values` by row or `(days, columns, 24)`."""
    table = np.moveaxis(values, 1, -1).reshape(-1, values.shape[1])
    return np.asarray(table, dtype=np.float64)


def by_group(
    contributions: np.ndarray, groups: np.ndarray
) -> tuple[list[str], np.ndarray]:
    names = _ordered(dict.fromkeys(groups))
    return names, np.stack(
        [of_group(contributions, groups, name) for name in names], axis=1
    )


def of_group(contributions: np.ndarray, groups: np.ndarray, name: str) -> np.ndarray:
    return contributions[:, groups == name].sum(axis=1)


def members(columns: np.ndarray, groups: np.ndarray, name: str) -> np.ndarray:
    from xai_epf.inputs.columns import hour_of

    found = np.flatnonzero(groups == name)
    if len(found) == 1:
        return found
    return np.array(sorted(found, key=lambda j: hour_of(str(columns[j]))))


def pairs(
    inputs: np.ndarray,
    columns: np.ndarray,
    groups: np.ndarray,
    contributions: np.ndarray,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    found = members(columns, groups, name)
    if len(found) == 1:
        return inputs[:, found[0]], contributions[:, found[0]]
    # Of a family that predicts whole days, at the row of a day and an hour, the column
    # of that hour.
    x = inputs[:, found]
    y = contributions.reshape(len(inputs), HOURS_PER_DAY, -1)[
        :, np.arange(len(found)), found
    ]
    return x.ravel(), y.ravel()


def line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope per GW, and intercept."""
    # In `float64`: with the saved `float32`, `polyfit` fits in `float32`.
    x, y = (np.asarray(one, dtype=np.float64) for one in (x, y))
    slope, intercept = np.polyfit(x / PER_GW, y, 1)
    return float(slope), float(intercept)


def present(groups: np.ndarray, at_the_hour: Collection[str]) -> list[str]:
    return [str(name) for name in dict.fromkeys(groups) if name in at_the_hour]


def by_pair(
    interactions: np.ndarray, groups: np.ndarray, at_the_hour: Collection[str]
) -> dict[str, dict[str, np.ndarray]]:
    """Under a group's own name stands its effect without interactions.

    Under another's, theirs in `float64`, doubled, because SHAP splits that of a pair in
    equal parts between its two columns.
    """
    values = np.asarray(interactions, dtype=np.float64)
    columns = {
        name: np.flatnonzero(groups == name).item()
        for name in present(groups, at_the_hour)
    }
    return {
        name: {
            other: values[:, j, j]
            if other == name
            else 2 * values[:, j, groups == other].sum(axis=1)
            for other in _ordered(dict.fromkeys(groups))
        }
        for name, j in columns.items()
    }


def group_values(
    inputs: np.ndarray, columns: np.ndarray, groups: np.ndarray, count: int
) -> dict[str, np.ndarray]:
    inputs = np.asarray(inputs, dtype=np.float64)
    if len(inputs) < count:
        # A row a day, which stands for its 24.
        inputs = np.repeat(inputs, count // len(inputs), axis=0)
    return {
        name: _value(name, inputs[:, groups == name], columns[groups == name])
        for name in dict.fromkeys(groups)
    }


def _value(name: str, inputs: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Monday is 0 in the calendar's; a group with no one value a row gives NaN."""
    from xai_epf.inputs.columns import DAY_OF_WEEK

    rows = np.arange(len(inputs))
    if len(columns) == 1:
        return inputs[:, 0]
    if len(columns) == HOURS_PER_DAY:
        return inputs[rows, rows % HOURS_PER_DAY]
    if name != CALENDAR:
        return np.full(len(inputs), np.nan)
    days = inputs[:, np.char.startswith(columns, DAY_OF_WEEK)]
    if days.shape[1] == 1:
        return days[:, 0]
    return days.argmax(axis=1).astype(float)


def _ordered(names: Iterable[str]) -> list[str]:
    """Series go first: the matrices mix the calendar with them."""
    from xai_epf.inputs.columns import DATE

    names = [str(name) for name in names]
    last = [name for name in (CALENDAR, DATE) if name in names]
    return [name for name in names if name not in last] + last
