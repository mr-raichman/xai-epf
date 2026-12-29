"""What the dataset is made of: its span of days, its series, the indicators of each."""

import datetime as dt
from typing import NamedTuple

from xai_epf.inputs.information import SERIES
from xai_epf.inputs.information_sets import Resolved

# The scheduled wind, which is never zero, is the schedule's anchor: an hour that the
# anchor publishes and an indicator of the schedule does not is zero in it, also before
# the indicator's first day and past its last. It is no series.
_ANCHOR_ID = 12


class Indicator(NamedTuple):
    """`aggregation` is ESIOS's `time_agg`, `average` or `sum`; `anchor`, a folder.

    With `only`, `geography` must be the only one of the file; without, it is chosen
    among those it carries.
    """

    id: int
    aggregation: str
    geography: str
    only: bool
    anchor: str | None


class Contents(NamedTuple):
    """`series` has the indicators each one sums; `indicators`, each by its folder.

    An anchor stands before the ones anchored to it.
    """

    span: tuple[dt.date, dt.date]
    series: dict[str, list[int]]
    indicators: dict[str, Indicator]


def contents() -> Contents:
    from xai_epf.inputs.information_sets import every

    sets = every()
    series = _in_dataset(sets)
    return Contents(_span(sets), series, _asked(series))


def folder(series: str, number: int) -> str:
    return f"{series}_{number}"


def _span(sets: dict[str, Resolved]) -> tuple[dt.date, dt.date]:
    from xai_epf.inputs.days import DAYS_PER_WEEK
    from xai_epf.inputs.information import REFERENCE_LAG
    from xai_epf.parameters import DEVELOPMENT

    lags = [
        lag for one in sets.values() for read in one.series.values() for lag in read
    ]
    lags += [REFERENCE_LAG for one in sets.values() if one.reference]
    # The naive forecast copies the week before.
    before = dt.timedelta(days=max([*lags, DAYS_PER_WEEK]))
    return DEVELOPMENT[0] - before, DEVELOPMENT[1]


def _in_dataset(sets: dict[str, Resolved]) -> dict[str, list[int]]:
    from xai_epf.inputs.information import PRICE

    read = {PRICE} | {name for one in sets.values() for name in one.series}
    read |= {one.reference for one in sets.values() if one.reference}
    return {name: row.ids for name, row in SERIES.items() if name in read}


def _asked(series: dict[str, list[int]]) -> dict[str, Indicator]:
    from xai_epf.inputs.information_sets import kind_of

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
    from xai_epf.inputs.information import KINDS

    kind = KINDS[kind_name]
    return Indicator(number, kind.aggregation, kind.geography, kind.only, anchor)
