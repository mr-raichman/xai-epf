"""The market's clock: the zone its days and hours are counted in."""

import datetime as dt
import zoneinfo

import numpy as np
import pandas as pd

_MARKET = zoneinfo.ZoneInfo("Europe/Madrid")


def midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(), _MARKET)


def local(timestamp: float) -> dt.datetime:
    return dt.datetime.fromtimestamp(timestamp, _MARKET)


def dates(instants: pd.DatetimeIndex | list[pd.Timestamp]) -> np.ndarray:
    return pd.DatetimeIndex(instants).tz_convert(_MARKET).date


def hours(first: dt.date, last: dt.date) -> pd.DatetimeIndex:
    """Give 23 or 25 to a day of a clock change."""
    start = pd.Timestamp(first).tz_localize(_MARKET)
    end = pd.Timestamp(last).tz_localize(_MARKET) + pd.DateOffset(days=1)
    return pd.date_range(start, end, freq="h", inclusive="left")
