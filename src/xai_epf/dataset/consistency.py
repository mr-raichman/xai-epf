"""What makes the dataset inconsistent: hours or days wrong, or values absent.

Each error it refuses would later give a plausible number instead of failing: a repeated
day and hour would double its weight, rows out of order or a missing day would shift the
lags towards a day that is not the right one, a day without its 24 hours would misalign
the hours, and an absent value would propagate to the model.
"""

import numpy as np
import pandas as pd

from xai_epf import Refusal, wording

# The hours of the blackout, which ESIOS publishes in no indicator of the schedule, the
# anchor included. No other absence is declared, and it is not filled.
_BLACKOUT = pd.date_range("2025-04-28 12:00", "2025-04-29 23:00", freq="h")


def check(table: pd.DataFrame) -> None:
    """Refuse the dataset if it is not consistent.

    `table` has a row per day and hour, with the day, `YYYY-MM-DD`, and the hour, from 0
    to 23, as index, and a column per series.
    """
    days = pd.to_datetime(table.index.get_level_values(0), format="%Y-%m-%d")
    hours = table.index.get_level_values(1)
    _check_rows(table.index, days, hours)
    instants = days + pd.to_timedelta(hours, unit="h")
    for name in table.columns:
        _check_values(name, table[name].to_numpy(), instants)


def _check_rows(rows: pd.Index, days: pd.DatetimeIndex, hours: pd.Index) -> None:
    """Refuse rows that are not each hour of each day, once and in order.

    `days` and `hours` are those of each of the `rows`.
    """
    from xai_epf.days import HOURS_PER_DAY

    repeated = int(rows.duplicated().sum())
    if repeated:
        raise _inconsistent(
            wording.counted(
                repeated,
                "row repeats a day and an hour",
                "rows repeat a day and an hour",
            )
        )
    if not rows.is_monotonic_increasing:
        raise _inconsistent("the rows are not in order")
    present = days.unique()
    missing = pd.date_range(present[0], present[-1], freq="D").difference(present)
    if len(missing):
        span = f"from {present[0].date()} to {present[-1].date()}"
        raise _inconsistent(
            wording.with_first(
                len(missing),
                f"day with no row {span}",
                f"days with no row {span}",
                missing[0].date(),
            )
        )
    outside = int((~np.isin(hours, np.arange(HOURS_PER_DAY))).sum())
    if outside:
        wrong_hour = f"an hour outside 0 to {HOURS_PER_DAY - 1}"
        raise _inconsistent(
            wording.counted(
                outside, f"row with {wrong_hour}", f"rows with {wrong_hour}"
            )
        )
    counts = days.value_counts()
    short = counts.index[counts != HOURS_PER_DAY].sort_values()
    if len(short):
        raise _inconsistent(
            wording.with_first(
                len(short),
                f"day without {HOURS_PER_DAY} hours",
                f"days without {HOURS_PER_DAY} hours",
                short[0].date(),
            )
        )


def _check_values(name: str, values: np.ndarray, instants: pd.DatetimeIndex) -> None:
    """Refuse a series with an absent value that is not declared.

    It is looked for from the first to the last day with some value, because outside
    them the series has nothing.
    """
    absent = np.isnan(values)
    if absent.all():
        raise _inconsistent(f"the series {name} has no value")
    days = instants.normalize()
    present = days[~absent]
    span = (days >= present[0]) & (days <= present[-1])
    undeclared = instants[span & absent].difference(_unpublished(name))
    if len(undeclared):
        values_absent = wording.with_first(
            len(undeclared),
            "absent value",
            "absent values",
            f"at {undeclared[0]:%Y-%m-%d %H:%M}",
        )
        raise _inconsistent(f"the series {name} has {values_absent}")


def _unpublished(name: str) -> pd.DatetimeIndex:
    """Return the hours of a series that the source did not publish."""
    from xai_epf.information_sets import kind_of

    return _BLACKOUT if kind_of(name).anchored else pd.DatetimeIndex([])


def _inconsistent(detail: str) -> Refusal:
    return Refusal(f"the dataset is not consistent: {detail}")
