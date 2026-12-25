"""The two matrices the models read, aligned by delivery day.

No input column carries the price it explains or anything of what happens on the
delivery day: it carries what could be expected at the auction of the day before, at
12:00, even if it is published later.
"""

import datetime as dt
from collections.abc import Iterable, Mapping
from typing import NamedTuple

import pandas as pd

from xai_epf.run.lagged import lagged
from xai_epf.shared.calendar.days_per_week import DAYS_PER_WEEK
from xai_epf.shared.calendar.hour_columns import HOUR_COLUMNS
from xai_epf.shared.information_sets.information import PRICE, REFERENCE_LAG, Resolved
from xai_epf.shared.information_sets.series_column import column


class Matrices(NamedTuple):
    """The two matrices of an information set, and what else the families read of them.

    `daily` and `hourly` are the pairs `(X, y)` a family takes, the `y` the price or,
    with a reference, the distance of each hour to that of its day; `actual`, the price
    of the daily one's rows; `price`, the whole price series, from which the copies
    copy; `reference`, the reference of each row of the daily one, or `None`; `deleted`,
    the deleted days with their reason, as `_deleted` returns them; and `information`,
    the resolved information set.
    """

    daily: tuple[pd.DataFrame, pd.DataFrame]
    hourly: tuple[pd.DataFrame, pd.Series]
    actual: pd.DataFrame
    price: pd.DataFrame
    reference: pd.Series | None
    deleted: dict[dt.date, str | list[str]]
    information: Resolved

    def tables(self) -> tuple[pd.DataFrame | pd.Series | None, ...]:
        """Return all that is read of the matrices, each table in its place."""
        return (*self.daily, *self.hourly, self.actual, self.price, self.reference)


def _build(
    series: Mapping[str, pd.DataFrame], information: dict[str, list[int]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the daily matrix, `(X, y)` with the price as `y`, without incomplete rows.

    An absent day removes the rows that need it instead of shifting them. `series` are
    the series by name, each with the 24 hours of each day, and `information` says which
    enter and at which lags, those of each series by its name. It fails if the price
    does not have the columns `HOUR_COLUMNS`.
    """
    import numpy as np

    from xai_epf.shared.calendar.calendar_columns import DAY_OF_WEEK_COLUMNS

    price = series[PRICE]
    if list(price.columns) != HOUR_COLUMNS:
        raise ValueError(
            f"the columns from {HOUR_COLUMNS[0]} to {HOUR_COLUMNS[-1]} were expected, "
            f"and not {', '.join(map(str, price.columns))}"
        )

    blocks = [
        lagged(series[name], lag, price.index).add_prefix(f"{column(name, lag)}_")
        for name, lags in information.items()
        for lag in lags
    ]
    blocks.append(
        pd.DataFrame(
            np.eye(DAYS_PER_WEEK)[pd.DatetimeIndex(price.index).dayofweek],
            index=price.index,
            columns=DAY_OF_WEEK_COLUMNS,
        )
    )
    features = pd.concat(blocks, axis="columns", sort=False)

    complete = features.notna().all(axis="columns")
    return features[complete], price[complete]


def _per_hour(
    X: pd.DataFrame, y: pd.DataFrame, at_the_hour: Iterable[str] = ()
) -> tuple[pd.DataFrame, pd.Series]:
    """Spread each row into one per hour of the day, with the hour as a column.

    The index is still the delivery day, repeated 24 times, so that the partition still
    chooses by day there.

    A series of `at_the_hour` leaves there its 24 columns for a single one, the value of
    the row's hour, as Trebbien et al. (2023) take the forecasts.
    """
    from xai_epf.shared.calendar.calendar_columns import HOUR
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from xai_epf.shared.calendar.row_hours import row_hours

    rows = X.loc[X.index.repeat(HOURS_PER_DAY)]
    rows[HOUR] = row_hours(len(X))
    for name in at_the_hour:
        columns = _hours_of(name)
        rows = rows.drop(columns=columns)
        rows[name] = X[columns].to_numpy().reshape(-1)
    return rows, pd.Series(y.to_numpy().reshape(-1), index=rows.index, name=PRICE)


def _hours_of(name: str) -> list[str]:
    """Return the 24 columns of a series at a lag, `name`, in the daily matrix."""
    return [f"{name}_{hour}" for hour in HOUR_COLUMNS]


def _lacking(
    series: Mapping[str, pd.DataFrame],
    needed: Iterable[tuple[str, int]],
    days: pd.DatetimeIndex,
) -> dict[pd.Timestamp, list[str]]:
    """Return, of each day of `days` that lacks some column, those it lacks.

    `needed` are the pairs `(series, lag)` each day reads, and a column is named as
    `column` names it. `series` are the series by name, as in `_build`.
    """
    absent = pd.DataFrame(
        {
            column(name, lag): lagged(series[name], lag, days).isna().any(axis=1)
            for name, lag in needed
        }
    )
    return {
        day: list(absent.columns[lacks])
        for day, lacks in zip(days, absent.to_numpy(), strict=True)
        if lacks.any()
    }


def _references(price: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """Return the reference of each day: the mean of the price of the day before.

    Each hour weighs in it by the forecast of `weights` of the same hour and the same
    day. A day that lacks some hour of either of the two has none.
    """
    before = price.shift(REFERENCE_LAG, freq="D")
    weighing = lagged(weights, REFERENCE_LAG, before.index).to_numpy()
    values = (before.to_numpy() * weighing).sum(axis=1) / weighing.sum(axis=1)
    return pd.Series(values, index=before.index)


def matrices(series: Mapping[str, pd.DataFrame], information_set: Resolved) -> Matrices:
    """Return a resolved information set's matrices, `information_set`, as `Matrices`.

    Each family takes the forecasts and the schedule as its source takes a forecast: the
    daily one, the network's, with the 24 hours of each series, and the hourly one, the
    tree's and that of the models of one hour, with that of the row's hour. The price,
    if it enters, is there with its 24 hours in both. A row without a reference, in an
    information set that has one, is not there. The deleted days are those of
    `DEVELOPMENT` that are not split, as `_deleted` says.
    """
    from xai_epf.parameters import DEVELOPMENT
    from xai_epf.shared.information_sets.information import kind_of

    lags, weights = information_set.series, information_set.reference
    X, price = _build(series, lags)
    reference = None
    if weights:
        reference = _references(series[PRICE], series[weights]).reindex(X.index)
        kept = reference.notna().to_numpy()
        X, price, reference = X[kept], price[kept], reference[kept]
    y = price if reference is None else price.sub(reference, axis="index")
    at_the_hour = tuple(
        column(name, lag)
        for name, read in lags.items()
        if kind_of(name).at_the_hour
        for lag in read
    )
    # The price of the same day, the one predicted, too.
    needed = [(PRICE, 0)] + [(name, lag) for name, read in lags.items() for lag in read]
    if weights:
        needed += [(PRICE, REFERENCE_LAG), (weights, REFERENCE_LAG)]
    days = pd.date_range(*DEVELOPMENT, freq="D")
    return Matrices(
        (X, y),
        _per_hour(X, y, at_the_hour=at_the_hour),
        price,
        series[PRICE],
        reference,
        _deleted(DEVELOPMENT, _lacking(series, dict.fromkeys(needed), days)),
        information_set,
    )


def _deleted(
    period: tuple[dt.date, dt.date], lacking: Mapping[pd.Timestamp, list[str]]
) -> dict[dt.date, str | list[str]]:
    """Return the days of the period that are not split, each with its reason.

    The weeks are counted from the first day of the period, and every one that has some
    day of `lacking`, the columns it lacks by day, leaves; and also the last days, which
    make no whole week. The reason of a day of `lacking` is its columns, and that of
    each other, `WEEK` or `NO_WHOLE_WEEK`. The days are `datetime.date`, in order.
    """
    from xai_epf.run.deletion_reasons import NO_WHOLE_WEEK, WEEK

    days = pd.date_range(*period, freq="D")
    whole = len(days) - len(days) % DAYS_PER_WEEK
    weeks = [
        days[start : start + DAYS_PER_WEEK] for start in range(0, whole, DAYS_PER_WEEK)
    ]
    leaving = [week for week in weeks if not lacking.keys().isdisjoint(week)]
    return {day.date(): lacking.get(day, WEEK) for week in leaving for day in week} | {
        day.date(): NO_WHOLE_WEEK for day in days[whole:]
    }
