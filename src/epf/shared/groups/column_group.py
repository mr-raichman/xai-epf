"""Which group a column of a matrix belongs to: its series at a lag, or the calendar."""


def group(column, information_set):
    """Torna el grup d'una columna: la sèrie a un retard d'on surt, o el calendari.

    Els grups són les columnes de les sèries d'`information_set` a cada retard, com les
    diu `series_column.column`, `price_lag1`; un grup té la columna del seu nom i les de
    les seves hores, `price_lag1_h05`, i cap altra. Una columna que només afegeix un
    model en dona el grup ell mateix.
    """
    from epf.shared.information_sets import series_column
    from epf.shared.groups.seriesless_groups import CALENDAR
    from epf.shared.calendar.hour_columns import HOUR_COLUMNS

    for name, lags in information_set.series.items():
        for lag in lags:
            found = series_column.column(name, lag)
            hour = column.removeprefix(f"{found}_")
            if column == found or (hour != column and hour in HOUR_COLUMNS):
                return found
    return CALENDAR
