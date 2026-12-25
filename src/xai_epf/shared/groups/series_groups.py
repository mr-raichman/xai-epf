"""The groups the information sets make: each series at each lag one reads it at."""


def groups() -> dict[str, tuple[str, int]]:
    """Return each group some information set makes, with its series and its lag.

    A group is named as the column of a series at a lag, as `column` names it.
    """
    from xai_epf.shared.information_sets.information import every
    from xai_epf.shared.information_sets.series_column import column

    return {
        column(name, lag): (name, lag)
        for one in every().values()
        for name, lags in one.series.items()
        for lag in lags
    }
