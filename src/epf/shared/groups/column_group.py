"""Which group a column of a matrix belongs to: its series at a lag, or the calendar."""


def groups(columns, information_set):
    """Return the group of each column: the series at a lag it is of, or the calendar.

    The groups are the columns of the series of `information_set` at each lag, as
    `series_column.column` names them, `price_lag1`; a group has the column of its name
    and those of its hours, `price_lag1_h05`, and no other. Of a column that only a
    model adds, the model itself gives the group.
    """
    import numpy as np

    from epf.shared.information_sets import series_column

    named = [
        series_column.column(name, lag)
        for name, lags in information_set.series.items()
        for lag in lags
    ]
    return np.array([_group(column, named) for column in columns])


def _group(column, named):
    """Return which of the groups `named` a column is of, or the calendar if of none."""
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS
    from epf.shared.groups.seriesless_groups import CALENDAR

    for name in named:
        hour = column.removeprefix(f"{name}_")
        if column == name or (hour != column and hour in HOUR_COLUMNS):
            return name
    return CALENDAR
