"""The order groups are told in: the series, then the calendar and the day counter."""

from collections.abc import Iterable


def ordered(names: Iterable[str]) -> list[str]:
    """Return groups with the series in order, and the calendar and the counter last.

    The matrices mix the calendar with the series.
    """
    from xai_epf.shared.groups.seriesless_groups import CALENDAR, DATE

    names = [str(name) for name in names]
    last = [name for name in (CALENDAR, DATE) if name in names]
    return [name for name in names if name not in last] + last
