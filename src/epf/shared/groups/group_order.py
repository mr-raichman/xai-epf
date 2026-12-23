"""The order groups are told in: the series, then the calendar and the day counter."""


def ordered(names):
    """Torna uns grups amb les sèries en ordre, i el calendari i el comptador al final.

    Les matrius barregen el calendari amb les sèries.
    """
    from epf.shared.groups.seriesless_groups import CALENDAR, DATE

    names = [str(name) for name in names]
    last = [name for name in (CALENDAR, DATE) if name in names]
    return [name for name in names if name not in last] + last
