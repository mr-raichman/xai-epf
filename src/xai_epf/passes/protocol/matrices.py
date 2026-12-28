"""The daily and the hourly matrix of an information set, a row a day or an hour.

No input column carries the price it explains or anything of what happens on the
delivery day: it carries what could be expected at the auction of the day before, at
12:00, even if it is published later.
"""

import datetime as dt
from collections.abc import Iterable, Mapping
from typing import Literal, NamedTuple

import pandas as pd

from xai_epf.columns import column, hour_columns
from xai_epf.days import lagged
from xai_epf.information import PRICE, REFERENCE_LAG
from xai_epf.information_sets import Resolved
from xai_epf.passes.models.family import Rows


class Matrices(NamedTuple):
    """The two matrices of an information set, and what else is read with them.

    What `daily` and `hourly` predict is the price or, with a reference, the distance of
    each hour to that of its day. `actual` is the price of the days of the daily one;
    `price`, that of every day there is, which the copies copy; `reference`, that of
    each row of the daily one; and `deleted`, the days that are not dealt, each with its
    reason.
    """

    daily: Rows
    hourly: Rows
    actual: pd.DataFrame
    price: pd.DataFrame
    reference: pd.Series | None
    deleted: dict[dt.date, str | list[str]]
    information: Resolved

    def rows(self, matrix: Literal["daily", "hourly"], *, in_price: bool) -> Rows:
        """Return a matrix with what is predicted from it, or with the price itself.

        They are the same without a reference.
        """
        held = self.daily if matrix == "daily" else self.hourly
        if not in_price:
            return held
        if matrix == "daily":
            return Rows(held.X, self.actual)
        return _predicting(held.X, self.actual)

    def tables(self) -> tuple[pd.DataFrame | pd.Series | None, ...]:
        """Return all that is read of the matrices, in the order it is fingerprinted."""
        return (*self.daily, *self.hourly, self.actual, self.price, self.reference)


def matrices(series: Mapping[str, pd.DataFrame], information_set: Resolved) -> Matrices:
    """Return the matrices of an information set, from each series in days by hours.

    Each takes the forecasts and the schedule as its source takes a forecast: the daily
    one, the network's, the 24 hours of each series; and the hourly one, the tree's and
    that of the models of one hour, the value at the row's hour. The price, where it is
    an input, has its 24 hours in both. A row without a reference, in an information set
    that has one, is not there.
    """
    from xai_epf.information_sets import kind_of
    from xai_epf.parameters import DEVELOPMENT
    from xai_epf.passes import split

    lags, weights = information_set.series, information_set.reference
    X, price = _build(series, lags)
    reference = None
    if weights:
        reference = _references(series[PRICE], series[weights]).reindex(X.index)
        kept = reference.notna().to_numpy()
        X, price, reference = X[kept], price[kept], reference[kept]
    y = price if reference is None else price.sub(reference, axis="index")
    at_the_hour = [
        column(name, lag)
        for name, read in lags.items()
        if kind_of(name).at_the_hour
        for lag in read
    ]
    # The price of the day delivered, the one predicted, too.
    needed = [(PRICE, 0)] + [(name, lag) for name, read in lags.items() for lag in read]
    if weights:
        needed += [(PRICE, REFERENCE_LAG), (weights, REFERENCE_LAG)]
    days = pd.date_range(*DEVELOPMENT, freq="D")
    return Matrices(
        Rows(X, y),
        _per_hour(X, y, at_the_hour),
        price,
        series[PRICE],
        reference,
        split.deleted(_lacking(series, dict.fromkeys(needed), days)),
        information_set,
    )


def _build(
    series: Mapping[str, pd.DataFrame], lags: Mapping[str, list[int]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the inputs of the daily matrix and the price, without incomplete rows.

    An absent day removes the rows that need it instead of shifting them.
    """
    import numpy as np

    from xai_epf.columns import DAY_OF_WEEK_COLUMNS
    from xai_epf.days import DAYS_PER_WEEK, HOUR_COLUMNS

    price = series[PRICE]
    if list(price.columns) != HOUR_COLUMNS:
        raise ValueError(
            f"the columns from {HOUR_COLUMNS[0]} to {HOUR_COLUMNS[-1]} were expected, "
            f"and not {', '.join(map(str, price.columns))}"
        )

    blocks = [
        lagged(series[name], lag, price.index).set_axis(
            hour_columns(column(name, lag)), axis="columns"
        )
        for name, read in lags.items()
        for lag in read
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


def _references(price: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """Return the reference of each day: the mean of the price of the day before.

    Each hour weighs in it by the forecast of `weights` of the same hour and the same
    day. A day that lacks some hour of either of the two has none.
    """
    before = price.shift(REFERENCE_LAG, freq="D")
    weighing = lagged(weights, REFERENCE_LAG, before.index).to_numpy()
    values = (before.to_numpy() * weighing).sum(axis=1) / weighing.sum(axis=1)
    return pd.Series(values, index=before.index)


def _per_hour(X: pd.DataFrame, y: pd.DataFrame, at_the_hour: Iterable[str]) -> Rows:
    """Spread each row into one per hour of the day, with the hour as a column.

    The index is still the delivery day, repeated 24 times, so that the rows are still
    cut by day. A series at a lag of `at_the_hour` leaves its 24 columns for a single
    one, the value at the row's hour, as Trebbien et al. (2023) take the forecasts.
    """
    from xai_epf.columns import HOUR
    from xai_epf.days import HOURS_PER_DAY, row_hours

    rows = X.loc[X.index.repeat(HOURS_PER_DAY)]
    rows[HOUR] = row_hours(len(X))
    for name in at_the_hour:
        columns = hour_columns(name)
        rows = rows.drop(columns=columns)
        rows[name] = X[columns].to_numpy().reshape(-1)
    return _predicting(rows, y)


def _predicting(X: pd.DataFrame, y: pd.DataFrame) -> Rows:
    """Return the rows of an hourly matrix, with what each day predicts, a row a day."""
    return Rows(X, pd.Series(y.to_numpy().reshape(-1), index=X.index, name=PRICE))


def _lacking(
    series: Mapping[str, pd.DataFrame],
    needed: Iterable[tuple[str, int]],
    days: pd.DatetimeIndex,
) -> dict[pd.Timestamp, list[str]]:
    """Return what each day lacks of what it needs, of the days that lack anything."""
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
