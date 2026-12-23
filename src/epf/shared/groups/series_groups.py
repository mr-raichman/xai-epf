"""The groups the information sets make: each series at each lag one reads it at."""


def groups():
    """Torna cada grup que fa algun information set, amb la seva sèrie i el seu retard.

    Un grup es diu com la columna d'una sèrie a un retard, com la diu `column`.
    """
    from epf.shared.information_sets.information import every
    from epf.shared.information_sets.series_column import column

    return {
        column(name, lag): (name, lag)
        for one in every().values()
        for name, lags in one.series.items()
        for lag in lags
    }
