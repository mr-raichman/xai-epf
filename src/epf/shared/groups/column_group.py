"""Which group a column of a matrix belongs to: its series at a lag, or the calendar."""


def group(column, information_set):
    """Return the group of a column: the series at a lag it comes from, or the calendar.

    The groups are the columns of the series of `information_set` at each lag, as
    `series_column.column` names them, `price_lag1`; a group has the column of its name
    and those of its hours, `price_lag1_h05`, and no other. Of a column that only a
    model adds, the model itself gives the group.
    """
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS
    from epf.shared.groups.seriesless_groups import CALENDAR
    from epf.shared.information_sets import series_column

    groups = [
        series_column.column(name, lag)
        for name, lags in information_set.series.items()
        for lag in lags
    ]
    for found in groups:
        hour = column.removeprefix(f"{found}_")
        if column == found or (hour != column and hour in HOUR_COLUMNS):
            return found
    return CALENDAR
