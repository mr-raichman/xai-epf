"""An indicator's values as days by hours, a clock change repaired."""

import pandas as pd

from xai_epf.dataset.esios.answer import Published

# Local hour that is missing on the last Sunday of March and repeated on the last of
# October.
_DST_HOUR = 2


def hourly(values: list[Published], anchor: set[pd.Timestamp] | None) -> pd.DataFrame:
    """Return the values of an indicator as days by hours.

    `anchor` are the instants that the anchor of the indicator published: an absent hour
    that the anchor published is zero in it, also before the first published day of the
    indicator and past its last. It refuses a value off the hour, which the grid of
    hours would leave out without saying so, like three of each four of an indicator
    served by quarters of an hour; and two values at the same instant, which of a single
    geography are a repeated hour and summed would double it.
    """
    from xai_epf import Refusal
    from xai_epf.dataset.esios import clock
    from xai_epf.dataset.esios.answer import instants
    from xai_epf.days import HOUR_COLUMNS

    served = instants(values)
    off = served[served != served.floor("h")]
    if len(off):
        raise Refusal(_counted(off, "value off the hour", "values off the hour"))
    repeated = served[served.duplicated()]
    if len(repeated):
        raise Refusal(
            _counted(
                repeated,
                "instant with more than one value",
                "instants with more than one value",
            )
        )
    series = pd.Series([value.value for value in values], index=served)

    published = set(clock.dates(served))
    first, last = min(published), max(published)
    if anchor:
        anchored = clock.dates(list(anchor))
        first, last = min(first, min(anchored)), max(last, max(anchored))

    grid = clock.hours(first, last)
    zero = grid.tz_convert("UTC").isin(list(anchor or ()))
    frame = pd.DataFrame(
        {
            "day": grid.tz_localize(None).normalize(),
            "value": series.reindex(grid.tz_convert("UTC")).to_numpy(),
            "zero": zero,
        }
    )
    frame.loc[frame["zero"], "value"] = frame.loc[frame["zero"], "value"].fillna(0.0)
    zero_days = set(frame.loc[frame["zero"], "day"].dt.date)
    frame = frame[frame["day"].dt.date.isin(published | zero_days)]

    rows = {
        day: _repair_dst(hours.tolist()) for day, hours in frame.groupby("day")["value"]
    }
    index = pd.DatetimeIndex(list(rows), name="day")
    return pd.DataFrame(list(rows.values()), index=index, columns=HOUR_COLUMNS)


def _counted(found: pd.DatetimeIndex, one: str, many: str) -> str:
    """Return `3 values off the hour, the first at 2019-05-01 08:15 UTC`.

    `found` are the instants of some values, in UTC, and `one` and `many` what they are
    in the singular and in the plural.
    """
    from xai_epf.wording import with_first

    return with_first(len(found), one, many, f"at {found[0]:%Y-%m-%d %H:%M} UTC")


def _repair_dst(hours: list[float]) -> list[float]:
    """Return 24 hours always, correcting the days of the clock change with means.

    The day of 23 hours gets the mean of the two neighbouring ones at the hour that is
    missing, and that of 25 merges the two repeated hours into their mean. It fails with
    a day of any other number of hours.
    """
    import statistics

    from xai_epf.days import HOURS_PER_DAY

    match len(hours) - HOURS_PER_DAY:
        case 0:
            return hours
        case -1:
            inserted = statistics.mean(hours[_DST_HOUR - 1 : _DST_HOUR + 1])
            return [*hours[:_DST_HOUR], inserted, *hours[_DST_HOUR:]]
        case 1:
            merged = statistics.mean(hours[_DST_HOUR : _DST_HOUR + 2])
            return [*hours[:_DST_HOUR], merged, *hours[_DST_HOUR + 2 :]]
    raise ValueError(f"a day of {len(hours)} hours")
