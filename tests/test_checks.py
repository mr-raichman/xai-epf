import pandas as pd
import pytest

from xai_epf import Refusal
from xai_epf.build import _check

DAYS = 10
NONE = pd.DatetimeIndex([])


def table_of(days=DAYS, names=("price",)):
    """Return a consistent dataset, of `days` days from 2024-01-01."""
    index = pd.MultiIndex.from_tuples(
        [
            (day.strftime("%Y-%m-%d"), hour)
            for day in pd.date_range("2024-01-01", periods=days, freq="D")
            for hour in range(24)
        ],
        names=["day", "hour"],
    )
    return pd.DataFrame({name: 50.0 for name in names}, index=index)


def test_a_coherent_dataset_passes():
    _check(table_of(), {"price": NONE})


def test_a_repeated_day_and_hour_is_refused():
    table = table_of()
    doubled = pd.concat([table, table.iloc[[30]]]).sort_index()
    with pytest.raises(Refusal, match="repeats a day and an hour"):
        _check(doubled, {"price": NONE})


def test_unsorted_rows_are_refused():
    with pytest.raises(Refusal, match="in order"):
        _check(table_of().iloc[::-1], {"price": NONE})


def test_a_day_missing_from_the_middle_is_refused_and_named():
    table = table_of()
    gap = table.drop("2024-01-05", level="day")
    with pytest.raises(Refusal, match="2024-01-05"):
        _check(gap, {"price": NONE})


def test_a_day_without_its_24_hours_is_refused():
    table = table_of()
    with pytest.raises(Refusal, match="1 day without 24 hours, 2024-01-03"):
        _check(table.drop(("2024-01-03", 23)), {"price": NONE})


def test_one_absent_value_is_refused_and_its_series_named():
    table = table_of(names=("price", "demand_fcst"))
    table.iloc[50, 1] = None
    with pytest.raises(Refusal, match="the series demand_fcst has 1 absent value"):
        _check(table, {"price": NONE, "demand_fcst": NONE})


def test_only_the_declared_gap_may_be_absent():
    # A gap like that of the blackout, which ESIOS does not publish in the schedule.
    table = table_of()
    gap = pd.date_range("2024-01-03 12:00", "2024-01-04 23:00", freq="h")
    table.loc[("2024-01-03", slice(12, 23)), "price"] = None
    table.loc[("2024-01-04", slice(None)), "price"] = None
    _check(table, {"price": gap})
    # Right beside the gap, an absent hour is still refused.
    table.loc[("2024-01-03", 11), "price"] = None
    with pytest.raises(Refusal, match="2024-01-03 11:00"):
        _check(table, {"price": gap})
