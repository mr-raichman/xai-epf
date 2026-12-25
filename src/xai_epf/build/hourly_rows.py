"""When each value of a series in days by hours is, its hours one after another."""

import numpy as np
import pandas as pd

from xai_epf.shared.calendar.row_hours import row_hours


def written(days: pd.Index) -> tuple[pd.Index, np.ndarray]:
    """Return the day, `YYYY-MM-DD`, and the hour of each hour of `days`, as saved."""
    return _repeated(days).strftime("%Y-%m-%d"), row_hours(len(days))


def instants(days: pd.Index) -> pd.DatetimeIndex:
    """Return the local instant of each hour of `days`, to draw it in time."""
    return _repeated(days) + pd.to_timedelta(row_hours(len(days)), unit="h")


def _repeated(days: pd.Index) -> pd.DatetimeIndex:
    """Return the day of each hour of `days`."""
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    return pd.DatetimeIndex(days).repeat(HOURS_PER_DAY)
