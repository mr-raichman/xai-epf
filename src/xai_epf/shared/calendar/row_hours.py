"""The hour of each row of a table with a row an hour, its days one after another."""

import numpy as np


def row_hours(days: int) -> np.ndarray:
    """Return the hour of each row of a table of `days` days, from 0 to 23 in each."""
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    return np.tile(np.arange(HOURS_PER_DAY), days)
