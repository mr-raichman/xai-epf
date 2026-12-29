"""A local day as every table holds it: 24 hours, a column each, seven days a week.

The days of a clock change have 24 too.
"""

import numpy as np
import pandas as pd

HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7

HOUR_COLUMNS = [f"h{hour:02d}" for hour in range(HOURS_PER_DAY)]


def row_hours(days: int) -> np.ndarray:
    return np.tile(np.arange(HOURS_PER_DAY), days)


def instants(days: pd.Index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(days).repeat(HOURS_PER_DAY) + pd.to_timedelta(
        row_hours(len(days)), unit="h"
    )


def lagged(frame: pd.DataFrame, lag: int, days: pd.Index) -> pd.DataFrame:
    """Each day reads the row of `lag` days before, empty where `frame` lacks it."""
    return frame.shift(lag, freq="D").reindex(days)
