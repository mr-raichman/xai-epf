"""A series in days by hours read some days late, each day with an earlier one's row."""


def lagged(frame, lag, days):
    """Return, at each day of `days`, the row of `frame` of `lag` days before.

    An absent day leaves its row empty.
    """
    return frame.shift(lag, freq="D").reindex(days)
