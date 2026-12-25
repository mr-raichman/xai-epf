"""The value each group of columns takes at each row of a fitted model."""

from collections.abc import Mapping

import numpy as np


def group_values(model: Mapping[str, np.ndarray], count: int) -> dict[str, np.ndarray]:
    """Return the value of each group of a fitted model at each of `count` rows.

    A group of one column, the column; one of 24, that of the row's hour; the calendar,
    the day of the week, Monday 0; any other, NaN. The network saves the inputs per day,
    and each day stands there for its 24 rows.
    """
    inputs = np.asarray(model["inputs"], dtype=np.float64)
    if len(inputs) < count:
        inputs = np.repeat(inputs, count // len(inputs), axis=0)
    columns, groups = model["columns"], model["groups"]
    return {
        name: _value(name, inputs[:, groups == name], columns[groups == name])
        for name in dict.fromkeys(groups)
    }


def _value(name: str, inputs: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Return the value of the group `name` at each row, from its `columns` alone.

    `inputs` are the values of its columns.
    """
    from xai_epf.shared.calendar.calendar_columns import DAY_OF_WEEK
    from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS
    from xai_epf.shared.groups.seriesless_groups import CALENDAR

    rows = np.arange(len(inputs))
    if len(columns) == 1:
        return inputs[:, 0]
    if len(columns) == len(HOUR_COLUMNS):
        return inputs[rows, rows % len(HOUR_COLUMNS)]
    if name != CALENDAR:
        return np.full(len(inputs), np.nan)
    days = inputs[:, np.char.startswith(columns, DAY_OF_WEEK)]
    if days.shape[1] == 1:
        return days[:, 0]
    return days.argmax(axis=1).astype(float)
