"""A series in days by hours read some days late, each day with an earlier one's row."""

import pandas as pd


def lagged(frame: pd.DataFrame, lag: int, days: pd.Index) -> pd.DataFrame:
    """Return, at each day of `days`, the row of `frame` of `lag` days before.

    An absent day leaves its row empty.
    """
    return frame.shift(lag, freq="D").reindex(days)
