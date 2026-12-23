"""How a time zone is named and applied: the Spanish market's, through zoneinfo.

The market counts its days and its hours in one zone. Its answers are dates, instants
and hours as pandas and the standard library hold them, never the zone itself.
"""

import datetime as dt
import zoneinfo

import numpy as np
import pandas as pd

# The zone the Spanish day-ahead market counts its days and hours in.
_MARKET = zoneinfo.ZoneInfo("Europe/Madrid")


def market_midnight(day: dt.date) -> dt.datetime:
    """Return the first instant of the date `day` in the market's zone."""
    return dt.datetime.combine(day, dt.time(), _MARKET)


def market_time(timestamp: float) -> dt.datetime:
    """Return the instant of the POSIX `timestamp` as the market's clock tells it."""
    return dt.datetime.fromtimestamp(timestamp, _MARKET)


def market_dates(instants: pd.DatetimeIndex | list[pd.Timestamp]) -> np.ndarray:
    """Return the date in the market's zone of each of the aware `instants`."""
    return pd.DatetimeIndex(instants).tz_convert(_MARKET).date


def market_hours(first: dt.date, last: dt.date) -> pd.DatetimeIndex:
    """Return each hour, in the market's zone, of the dates from `first` to `last`.

    Both are dates and `last` is included. A day of a change of hour has 23 or 25.
    """
    start = pd.Timestamp(first).tz_localize(_MARKET)
    end = pd.Timestamp(last).tz_localize(_MARKET) + pd.DateOffset(days=1)
    return pd.date_range(start, end, freq="h", inclusive="left")
