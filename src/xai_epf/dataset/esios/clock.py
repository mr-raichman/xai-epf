"""The market's clock: the zone its days and hours are counted in."""

import datetime as dt
import zoneinfo

import numpy as np
import pandas as pd

_MARKET = zoneinfo.ZoneInfo("Europe/Madrid")


def midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(), _MARKET)


def local(timestamp: float) -> dt.datetime:
    """Return the market's time at a POSIX timestamp."""
    return dt.datetime.fromtimestamp(timestamp, _MARKET)


def dates(instants: pd.DatetimeIndex | list[pd.Timestamp]) -> np.ndarray:
    """Return the market's date at each of the aware `instants`."""
    return pd.DatetimeIndex(instants).tz_convert(_MARKET).date


def hours(first: dt.date, last: dt.date) -> pd.DatetimeIndex:
    """Return each hour from the start of `first` to the end of `last`.

    A day of a clock change has 23 or 25.
    """
    start = pd.Timestamp(first).tz_localize(_MARKET)
    end = pd.Timestamp(last).tz_localize(_MARKET) + pd.DateOffset(days=1)
    return pd.date_range(start, end, freq="h", inclusive="left")
