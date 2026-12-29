"""The tests of how a saved explanation is read."""

from typing import NamedTuple

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.tables import numbered
from xai_epf.inputs.columns import (
    CALENDAR,
    DATE,
    DAY_COUNTER,
    DAY_OF_WEEK,
    DAY_OF_WEEK_COLUMNS,
    HOUR,
    hour_columns,
)
from xai_epf.inputs.days import HOURS_PER_DAY
from xai_epf.measures.explanations import contributions as read

# The columns of each group: 24, one, the calendar's, the weekday of seven or of one,
# the counter, and two, which are neither the hours nor a series.
_GROUPS = {
    "price_lag1": hour_columns("price_lag1"),
    "demand_fcst": ["demand_fcst"],
    CALENDAR: [*DAY_OF_WEEK_COLUMNS, HOUR],
    DATE: [DAY_COUNTER],
    "pair": ["pair_one", "pair_other"],
}
_NETWORK = _GROUPS | {
    "demand_fcst": hour_columns("demand_fcst"),
    CALENDAR: [DAY_OF_WEEK, HOUR],
}


class _Read(NamedTuple):
    """An explanation whose every cell differs, and how many days it is of."""

    columns: np.ndarray
    groups: np.ndarray
    inputs: np.ndarray
    values: np.ndarray
    days: int
    whole: bool

    def contributions(self) -> np.ndarray:
        return read.contributions(self.values)


@st.composite
def _read(draw: st.DrawFn, *, turned: bool = True) -> _Read:
    """Draw an explanation of some groups, their columns in any order if `turned`."""
    days, whole = draw(st.integers(1, 3)), draw(st.booleans())
    held = _NETWORK if whole else _GROUPS
    names = draw(st.lists(st.sampled_from(list(held)), min_size=1, unique=True))
    columns = [(one, name) for name in names for one in held[name]]
    ordered = draw(st.permutations(columns)) if turned else columns
    rows = days if whole else days * HOURS_PER_DAY
    cells = days * HOURS_PER_DAY * len(columns)
    shape = (days, len(columns), HOURS_PER_DAY) if whole else (rows, len(columns))
    return _Read(
        np.array([column for column, _ in ordered]),
        np.array([group for _, group in ordered]),
        -numbered(rows, len(columns)),
        numbered(1, cells).reshape(shape),
        days,
        whole,
    )


@pytest.mark.operation(of=read.contributions)
@given(drawn=_read())
def test_a_row_of_the_contributions_is_an_hour_of_a_day(drawn: _Read) -> None:
    """The row of a day and an hour holds what each column contributes to that hour."""
    found = drawn.contributions()
    assert found.shape == (drawn.days * HOURS_PER_DAY, len(drawn.columns))
    for row, values in enumerate(found):
        day, hour = divmod(row, HOURS_PER_DAY)
        own = drawn.values[day, :, hour] if drawn.whole else drawn.values[row]
        assert np.array_equal(values, own)


@pytest.mark.operation(of=read.by_group)
@given(drawn=_read(), at=st.integers(0, 200), moved=st.sampled_from([-3.0, 5.0]))
def test_a_column_contributes_to_its_group_alone(
    drawn: _Read, at: int, moved: float
) -> None:
    """What a column contributes more, its group contributes more, and no other does."""
    values = drawn.contributions()
    names, before = read.by_group(values, drawn.groups)
    assert sorted(names) == sorted(set(drawn.groups))
    column = at % len(drawn.groups)
    changed = values.copy()
    changed[:, column] += moved
    _, after = read.by_group(changed, drawn.groups)
    for name, difference in zip(names, (after - before).T, strict=True):
        assert np.all(difference == (moved if name == drawn.groups[column] else 0))


@pytest.mark.operation(of=read.members)
@given(drawn=_read())
def test_the_columns_of_a_group_come_in_the_order_of_hours(drawn: _Read) -> None:
    """The hours of a group come from the first, however its columns stand."""
    for name in {"price_lag1", "demand_fcst", DATE} & set(drawn.groups):
        found = drawn.columns[read.members(drawn.columns, drawn.groups, name)].tolist()
        assert found == (_NETWORK if drawn.whole else _GROUPS)[name]


@pytest.mark.operation(of=read.pairs)
@given(drawn=_read().filter(lambda drawn: "demand_fcst" in drawn.groups))
def test_a_contribution_is_paired_with_the_value_of_its_own_hour(drawn: _Read) -> None:
    """At a day and an hour, a value is paired with what it contributes to that hour."""
    values, columns = drawn.contributions(), drawn.columns.tolist()
    x, y = read.pairs(drawn.inputs, drawn.columns, drawn.groups, values, "demand_fcst")
    assert len(x) == len(y) == drawn.days * HOURS_PER_DAY
    for row, (value, contribution) in enumerate(zip(x, y, strict=True)):
        day, hour = divmod(row, HOURS_PER_DAY)
        own = hour_columns("demand_fcst")[hour] if drawn.whole else "demand_fcst"
        column = columns.index(own)
        assert value == drawn.inputs[day if drawn.whole else row, column]
        assert contribution == values[row, column]


@pytest.mark.operation(of=read.by_pair)
@given(
    drawn=_read().filter(lambda drawn: not drawn.whole),
    rows=st.integers(1, 3),
    name=st.sampled_from(["demand_fcst", DATE]),
)
def test_the_parts_of_a_series_are_its_whole_contribution(
    drawn: _Read, rows: int, name: str
) -> None:
    """A series' own effect and half its interactions add up to its contribution."""
    count = len(drawn.columns)
    # Of each row, what each column makes with each other: its sum is a contribution.
    table = numbered(1, rows * count * count).reshape(rows, count, count)
    found = read.by_pair(table, drawn.groups, [name])
    if name not in drawn.groups:
        assert found == {}
        return
    assert found.keys() == {name}
    assert found[name].keys() == set(drawn.groups)
    own = found[name].pop(name)
    its = table[:, drawn.groups == name][:, 0]
    assert np.array_equal(own, its[:, drawn.groups == name][:, 0])
    assert np.array_equal(own + sum(found[name].values()) / 2, its.sum(axis=1))


def _dated(drawn: _Read, weekdays: list[int]) -> np.ndarray:
    """Return the inputs of an explanation, the weekday of each day put in them."""
    inputs, columns = drawn.inputs.copy(), drawn.columns.tolist()
    said = np.repeat(weekdays[: drawn.days], len(inputs) // drawn.days)
    if DAY_OF_WEEK in columns:
        inputs[:, columns.index(DAY_OF_WEEK)] = said
    if DAY_OF_WEEK_COLUMNS[0] in columns:
        first = columns.index(DAY_OF_WEEK_COLUMNS[0])
        inputs[:, first : first + len(DAY_OF_WEEK_COLUMNS)] = np.eye(7)[said]
    return inputs


@pytest.mark.operation(of=read.group_values)
@given(
    # A matrix has the hours and the weekdays in their order, by which they are read.
    drawn=_read(turned=False),
    weekdays=st.lists(st.integers(0, 6), min_size=3, max_size=3),
)
def test_a_group_is_worth_at_a_row_what_it_is_at_its_hour(
    drawn: _Read, weekdays: list[int]
) -> None:
    """The value of a group at a row is its hour's, and the calendar's its weekday."""
    import math

    inputs, rows = _dated(drawn, weekdays), drawn.days * HOURS_PER_DAY
    found = read.group_values(inputs, drawn.columns, drawn.groups, rows)
    # By day and hour, the row of the inputs that says it.
    each = np.arange(rows).reshape(drawn.days, HOURS_PER_DAY)
    row = each // HOURS_PER_DAY if drawn.whole else each
    expected = {
        CALENDAR: np.repeat(weekdays[: drawn.days], HOURS_PER_DAY),
        "pair": np.full(rows, math.nan),
    }
    assert found.keys() == set(drawn.groups)
    for name, values in found.items():
        held = inputs[:, drawn.groups == name]
        hour = np.arange(HOURS_PER_DAY) % held.shape[1]
        at_the_hour = held[row, hour].ravel()
        assert np.array_equal(values, expected.get(name, at_the_hour), equal_nan=True)


@pytest.mark.formula(of=read.line)
def test_a_line_is_the_least_squares_one_per_gw() -> None:
    """A series' line is that of least squares of its contribution on its GW."""
    import statistics

    # At 0, 1 and 2 GW it contributes 1, 3 and 8.
    x, y = np.array([0.0, 1000.0, 2000.0]), np.array([1.0, 3.0, 8.0])
    expected = statistics.linear_regression([0, 1, 2], [1, 3, 8])
    assert read.line(x, y) == pytest.approx(tuple(expected))
