"""The days of the period no model reads, in the words a person is told them."""

import datetime as dt
from collections.abc import Mapping

from xai_epf.passes.split import NO_WHOLE_WEEK


def told(deleted: Mapping[dt.date, str | list[str]]) -> list[str]:
    """Return how many the deleted days are, then a line a stretch of them, if any.

    `deleted` has the reason of each, in the order of the days.
    """
    from xai_epf.days import DAYS_PER_WEEK
    from xai_epf.parameters import DEVELOPMENT
    from xai_epf.wording import counted

    if not deleted:
        return []
    period = (DEVELOPMENT[1] - DEVELOPMENT[0]).days + 1
    weeks = sum(why != NO_WHOLE_WEEK for why in deleted.values()) // DAYS_PER_WEEK
    gone = counted(len(deleted), "deleted day", "deleted days")
    of_them = counted(weeks, "week", "weeks")
    return [
        f"{gone} of the period, {of_them} of {period // DAYS_PER_WEEK}",
        *_stretches(deleted),
    ]


def _stretches(deleted: Mapping[dt.date, str | list[str]]) -> list[str]:
    """Return a line for each stretch of consecutive days with the same reason."""
    stretches: list[tuple[dt.date, dt.date, str | list[str]]] = []
    for day, why in deleted.items():
        first, last, before = stretches[-1] if stretches else (day, day, None)
        if before == why and (day - last).days == 1:
            stretches[-1] = (first, day, why)
        else:
            stretches.append((day, day, why))
    return [
        f"{first if first == last else f'from {first} to {last}'}: {_reason(why)}"
        for first, last, why in stretches
    ]


def _reason(why: str | list[str]) -> str:
    from xai_epf.passes.split import WEEK

    if why == WEEK:
        return "its week"
    if why == NO_WHOLE_WEEK:
        return "no whole week"
    return f"without {', '.join(why)}"
