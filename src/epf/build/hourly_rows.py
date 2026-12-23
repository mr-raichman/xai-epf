"""When each value of a series in days by hours is, its hours one after another."""

from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
from epf.shared.calendar.row_hours import row_hours


def written(days):
    """Return the day, `YYYY-MM-DD`, and the hour of each hour of `days`, as saved."""
    return days.repeat(HOURS_PER_DAY).strftime("%Y-%m-%d"), row_hours(len(days))


def instants(days):
    """Return the local instant of each hour of `days`, to draw it in time."""
    import pandas as pd

    return days.repeat(HOURS_PER_DAY) + pd.to_timedelta(row_hours(len(days)), unit="h")
