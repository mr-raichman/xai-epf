"""How a column of a matrix is named, and the group it is told in.

A group is a series at a lag, `price_lag1`: a column of that name, or one for each hour
of the day, `price_lag1_h05`. The columns that come from no series have groups of their
own.
"""

from collections.abc import Iterable

import numpy as np

from xai_epf.inputs.days import DAYS_PER_WEEK, HOUR_COLUMNS

HOUR = "hour"

# The day of the week, from Monday 0: one column with its number, or seven dummies.
DAY_OF_WEEK = "day_of_week"
DAY_OF_WEEK_COLUMNS = [f"{DAY_OF_WEEK}_{number}" for number in range(DAYS_PER_WEEK)]

# The days since the first of the period.
DAY_COUNTER = "day_counter"

# The groups of the columns that come from no series: the day counter's, and that of
# all the others.
DATE = "date"
CALENDAR = "calendar"


def column(name: str, lag: int) -> str:
    return f"{name}_lag{lag}" if lag else name


def hour_columns(name: str) -> list[str]:
    return [f"{name}_{hour}" for hour in HOUR_COLUMNS]


def hour_of(column: str) -> int:
    return HOUR_COLUMNS.index(column.rsplit("_", 1)[1])


def groups(columns: Iterable[str], series: dict[str, list[int]]) -> np.ndarray:
    named = [column(name, lag) for name, lags in series.items() for lag in lags]
    return np.array([_group(name, named) for name in columns])


def _group(name: str, named: list[str]) -> str:
    if name == DAY_COUNTER:
        return DATE
    for group in named:
        if name == group or name in hour_columns(group):
            return group
    # One whose name merely begins with a series' among them.
    return CALENDAR
