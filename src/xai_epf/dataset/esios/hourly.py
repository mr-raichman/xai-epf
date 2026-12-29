"""An indicator's values as days by hours, a clock change repaired."""

import pandas as pd

from xai_epf.dataset.esios.answer import Published

# Local hour that is missing on the last Sunday of March and repeated on the last of
# October.
_DST_HOUR = 2


def hourly(values: list[Published], anchor: set[pd.Timestamp] | None) -> pd.DataFrame:
    """Take an absent hour as zero where `anchor`, its anchor's instants, has it.

    Also before the first published day of the indicator and past its last.
    """
    from xai_epf import Refusal
    from xai_epf.dataset.esios import clock
    from xai_epf.dataset.esios.answer import instants
    from xai_epf.inputs.days import HOUR_COLUMNS

    served = instants(values)
    off = served[served != served.floor("h")]
    # The grid of hours would leave them out without saying so, like three of each four
    # of an indicator served by quarters of an hour.
    if len(off):
        raise Refusal(_counted(off, "value off the hour", "values off the hour"))
    repeated = served[served.duplicated()]
    # Of a single geography, they are a repeated hour, and summed would double it.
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
    from xai_epf.utils.wording import with_first

    return with_first(len(found), one, many, f"at {found[0]:%Y-%m-%d %H:%M} UTC")


def _repair_dst(hours: list[float]) -> list[float]:
    """Give a missing hour its two neighbours' mean, and a repeated one that of both."""
    import statistics

    from xai_epf.inputs.days import HOURS_PER_DAY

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
