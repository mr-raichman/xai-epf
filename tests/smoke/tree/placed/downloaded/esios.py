"""What ESIOS answers of each indicator the study asks for: small values, by a rule.

A value is told by its indicator and its hour alone, so that an answer is the same
whatever else is asked. They have what a computation of the study meets in the real
ones: the days of a clock change, a price at zero and below it, other countries' prices
beside Spain's, the forecasts beginning a week after the rest, the hours an indicator of
the schedule leaves out where it is zero, and those of the blackout, which no schedule
has. They are whole and of few digits, so that what a command writes of them is short.
"""

import datetime as dt
import math
from collections.abc import Callable, Iterator
from zoneinfo import ZoneInfo

# The days that have a value, some more on each side than the study reads.
FIRST = dt.date(2018, 12, 20)
LAST = dt.date(2026, 10, 1)

_MADRID = ZoneInfo("Europe/Madrid")
_HOUR = dt.timedelta(hours=1)

_FORECASTS_FROM = dt.date(2019, 1, 1)
_BLACKOUT = ("2025-04-28T12", "2025-04-30T00")
# From here on an hour of the schedule is served as the energy of its four quarters, and
# their mean is no hour's.
_QUARTERS_FROM = dt.date(2025, 10, 1)


def _noise(number: int, of: object, size: int) -> int:
    """Return a whole number from 0 to `size`, both included."""
    import zlib

    return zlib.crc32(f"{number} {of}".encode()) % (size + 1)


def _demand(at: dt.datetime) -> int:
    evening = 8 * math.sin(math.pi * (at.hour - 6) / 17)
    return round(28 + evening - 5 * (at.weekday() > 4) + _noise(1775, at, 3))


def _solar(at: dt.datetime) -> int:
    height = math.sin(math.pi * (at.hour - 7) / 13)
    season = 14 - 6 * math.cos(2 * math.pi * at.timetuple().tm_yday / 365)
    return max(0, round(height * (season + _noise(1779, at.date(), 4))))


def _wind(at: dt.datetime) -> int:
    return 3 + _noise(1777, at.date(), 14) + _noise(1777, at, 3)


def _price(at: dt.datetime) -> int:
    met = _solar(at) + _wind(at)
    price = 2 * (_demand(at) - met) + _noise(600, at.date(), 12) + _noise(600, at, 4)
    return price if price > 0 else -(price % 3 == 0)


def _between(first: int, last: int) -> Callable[[dt.datetime], bool]:
    return lambda at: first <= at.hour <= last


# Of each indicator, the folder of its files, its value at a local hour and the hours it
# is served at.
_SERVED: dict[
    int, tuple[str, Callable[[dt.datetime], int], Callable[[dt.datetime], bool]]
] = {
    12: ("wind_sched", lambda at: 1 + _wind(at), lambda _: True),
    600: ("price", _price, lambda _: True),
    1775: ("demand_fcst", _demand, lambda _: True),
    1779: ("solar_fcst", _solar, lambda _: True),
    1777: ("wind_fcst", _wind, lambda _: True),
    1: ("hydro_sched", lambda at: 4 + _noise(1, at, 5), _between(8, 23)),
    2: ("hydro_sched", lambda at: 1 + _noise(2, at.date(), 3), _between(20, 21)),
    3: ("hydro_sched", lambda at: 1 + _noise(3, at, 2), _between(22, 22)),
    # What the pumped storage consumes.
    25: ("hydro_sched", lambda at: -1 - _noise(25, at, 3), _between(3, 4)),
    # But one day of each month.
    4: ("nuclear_sched", lambda at: 6 + _noise(4, at, 2), lambda at: at.day != 15),
    9: ("gas_sched", lambda at: _noise(9, at, 6), _between(18, 22)),
    11: (
        "gas_sched",
        lambda _: 2,
        lambda at: at.date() in {dt.date(2025, 10, 16), dt.date(2026, 3, 10)},
    ),
    17: ("gas_sched", lambda at: 2 + _noise(17, at, 2), _between(6, 23)),
    7: (
        "coal_sched",
        lambda at: 1 + _noise(7, at, 4),
        lambda at: at.month in {1, 2, 11, 12} and at.hour in {19, 20},
    ),
    8: (
        "coal_sched",
        lambda at: 1 + _noise(8, at, 2),
        lambda at: at.date() < dt.date(2025, 9, 24) and at.hour >= 6,
    ),
}
_FORECASTS = {1775, 1777, 1779}
_PRICE = 600

# The number of each indicator, by the name of the folder of its files.
FOLDERS = {f"{series}_{number}": number for number, (series, _, _) in _SERVED.items()}


def answer(number: int, first: str, last: str, aggregation: str | None = None) -> bytes:
    """Return the answer to a query of an indicator: its values from a day to another.

    `aggregation` is how each hour is asked for, as ESIOS names it, that of the
    indicator's where none is said.
    """
    import json

    values = list(
        _values(
            number,
            dt.date.fromisoformat(first),
            dt.date.fromisoformat(last),
            aggregation,
        )
    )
    held = {"indicator": {"id": number, "values": values}}
    return json.dumps(held, ensure_ascii=False, separators=(",", ":")).encode()


def _values(
    number: int, first: dt.date, last: dt.date, aggregation: str | None
) -> Iterator[dict[str, object]]:
    _, value, serves = _SERVED[number]
    scheduled = number != _PRICE and number not in _FORECASTS
    geography = "España" if number == _PRICE else "Península"
    for at in _hours(max(first, FIRST), min(last, LAST)):
        if (
            not serves(at)
            or (number in _FORECASTS and at.date() < _FORECASTS_FROM)
            or (scheduled and _BLACKOUT[0] <= at.isoformat() < _BLACKOUT[1])
        ):
            continue
        held: float = value(at)
        if scheduled and aggregation == "average" and at.date() >= _QUARTERS_FROM:
            held /= 4
        instant = at.isoformat(timespec="milliseconds")
        # The other countries' prices, on a day of each month.
        if number == _PRICE and at.day == 1:
            yield {"value": held + 1, "datetime": instant, "geo_name": "Portugal"}
        yield {"value": held, "datetime": instant, "geo_name": geography}


def _hours(first: dt.date, last: dt.date) -> Iterator[dt.datetime]:
    """Yield each hour from a day to another, 23 or 25 on that of a clock change."""
    at = dt.datetime.combine(first, dt.time(), _MADRID).astimezone(dt.UTC)
    end = dt.datetime.combine(last + dt.timedelta(days=1), dt.time(), _MADRID)
    while at < end:
        yield at.astimezone(_MADRID)
        at += _HOUR
