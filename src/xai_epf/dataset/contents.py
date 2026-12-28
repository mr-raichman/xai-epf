"""What the dataset is made of: its span of days, its series, the indicators of each."""

import datetime as dt
from typing import NamedTuple

from xai_epf.information import SERIES
from xai_epf.information_sets import Resolved

# The scheduled wind, which is never zero, is the schedule's anchor: an hour that the
# anchor publishes and an indicator of the schedule does not is zero in it, also before
# the indicator's first day and past its last. It is no series.
_ANCHOR_ID = 12


class Indicator(NamedTuple):
    """How ESIOS serves an indicator: its number, and how it aggregates it each hour.

    `average` or `sum`, its `time_agg`; the geography taken of it and, with `only`,
    whether it must be the only one of the file or, without, whether it is chosen among
    those it carries; and the folder of the indicator that serves as its anchor, or
    `None`.
    """

    id: int
    aggregation: str
    geography: str
    only: bool
    anchor: str | None


class Contents(NamedTuple):
    """What the dataset is made of, whatever information set reads it.

    The first and the last day it has, `span`; each of its `series`, a column, with the
    indicators it sums; and each of the `indicators`, by the name of its folder, an
    anchor before the ones anchored to it.
    """

    span: tuple[dt.date, dt.date]
    series: dict[str, list[int]]
    indicators: dict[str, Indicator]


def contents() -> Contents:
    from xai_epf.information_sets import every

    sets = every()
    series = _in_dataset(sets)
    return Contents(_span(sets), series, _asked(series))


def folder(series: str, number: int) -> str:
    """Return the name of the folder of an indicator's downloaded files."""
    return f"{series}_{number}"


def _span(sets: dict[str, Resolved]) -> tuple[dt.date, dt.date]:
    """Return the period and, before it, the days that its first one reads.

    They are the longest lag of the information sets, those of the reference included,
    or, if it is shorter, the week that the naive forecast copies of the week before.
    """
    from xai_epf.days import DAYS_PER_WEEK
    from xai_epf.information import REFERENCE_LAG
    from xai_epf.parameters import DEVELOPMENT

    lags = [
        lag for one in sets.values() for read in one.series.values() for lag in read
    ]
    lags += [REFERENCE_LAG for one in sets.values() if one.reference]
    before = dt.timedelta(days=max([*lags, DAYS_PER_WEEK]))
    return DEVELOPMENT[0] - before, DEVELOPMENT[1]


def _in_dataset(sets: dict[str, Resolved]) -> dict[str, list[int]]:
    """Return the indicators of each series of the dataset, in the order of `SERIES`.

    They are the price, each series that some information set reads and the one that the
    reference weighs, if some set has one.
    """
    from xai_epf.information import PRICE

    read = {PRICE} | {name for one in sets.values() for name in one.series}
    read |= {one.reference for one in sets.values() if one.reference}
    return {name: row.ids for name, row in SERIES.items() if name in read}


def _asked(series: dict[str, list[int]]) -> dict[str, Indicator]:
    from xai_epf.information_sets import kind_of

    anchor = folder("wind_sched", _ANCHOR_ID)
    return {
        anchor: _served(_ANCHOR_ID, "schedule", None),
        **{
            folder(name, number): _served(
                number, SERIES[name].kind, anchor if kind_of(name).anchored else None
            )
            for name, ids in series.items()
            for number in ids
        },
    }


def _served(number: int, kind_name: str, anchor: str | None) -> Indicator:
    from xai_epf.information import KINDS

    kind = KINDS[kind_name]
    return Indicator(number, kind.aggregation, kind.geography, kind.only, anchor)
