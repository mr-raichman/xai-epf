"""The tests of the matrices of an information set."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf import parameters
from xai_epf.inputs.columns import DAY_OF_WEEK_COLUMNS, column, hour_columns
from xai_epf.inputs.days import HOUR_COLUMNS
from xai_epf.inputs.information import PRICE, SERIES
from xai_epf.inputs.information_sets import Resolved
from xai_epf.protocol import matrices as made
from xai_epf.protocol.matrices import Matrices

# The days of the price, which are those of the period: the first ones lack what they
# read of before.
_DAYS = 14
_FIRST = pd.Timestamp(parameters.DEVELOPMENT[0])
_PERIOD = [(_FIRST + pd.Timedelta(days=place)).date() for place in range(_DAYS)]
_WEIGHTS = "demand_fcst"
_LAGS = st.lists(st.integers(0, 3), min_size=1, max_size=2, unique=True)


class _Drawn(NamedTuple):
    series: dict[str, pd.DataFrame]
    information: Resolved

    def made(self) -> Matrices:
        """Return the matrices, the period cut to the days of the series."""
        from unittest import mock

        from xai_epf.protocol import split

        period = (_PERIOD[0], _PERIOD[-1])
        with (
            mock.patch.object(parameters, "DEVELOPMENT", period),
            mock.patch.object(split, "DEVELOPMENT", period),
        ):
            return made.matrices(self.series, self.information)

    def groups(self) -> dict[str, tuple[str, int]]:
        """Return each series and lag an input is of, by the name of its group."""
        return {
            column(name, lag): (name, lag)
            for name, read in self.information.series.items()
            for lag in read
        }

    def needed(self) -> list[tuple[str, int]]:
        """Return each series and lag a row reads, its reference's among them."""
        from xai_epf.inputs.information import REFERENCE_LAG

        lags = list(self.groups().values())
        if self.information.reference is None:
            return lags
        return [*lags, (PRICE, REFERENCE_LAG), (_WEIGHTS, REFERENCE_LAG)]

    def lacks(self, day: pd.Timestamp) -> list[str]:
        """Return the columns a day lacks some value of."""
        return [
            column(name, lag)
            for name, lag in dict.fromkeys(self.needed())
            for before in [day - pd.Timedelta(days=lag)]
            if before not in self.series[name].index
            or self.series[name].loc[before].isna().any()
        ]


def _frame(first: int, last: int, number: int) -> pd.DataFrame:
    """Return a series whose every value differs, and from any other's."""
    from tests.tables import numbered
    from xai_epf.inputs.days import HOURS_PER_DAY

    count = last - first
    return pd.DataFrame(
        numbered(count, HOURS_PER_DAY, 10_000 * number + 24 * first + 1),
        index=pd.date_range(_FIRST + pd.Timedelta(days=first), periods=count),
        columns=HOUR_COLUMNS,
    )


@st.composite
def _holed(draw: st.DrawFn, number: int) -> pd.DataFrame:
    """Draw a series that begins later, ends sooner and lacks an hour of some days."""
    frame = _frame(draw(st.integers(0, 3)), _DAYS - draw(st.integers(0, 2)), number)
    places = st.tuples(st.integers(0, len(frame) - 1), st.integers(0, 23))
    for day, hour in draw(st.sets(places, max_size=2)):
        frame.iloc[day, hour] = np.nan
    return frame


@st.composite
def _drawn(draw: st.DrawFn) -> _Drawn:
    """Draw an information set, and its series, each of its own days and with holes.

    The price has none: the dataset is refused where an hour of it is absent.
    """
    lags = {_WEIGHTS: draw(_LAGS)}
    if draw(st.booleans()):
        lags["hydro_sched"] = draw(_LAGS)
    if draw(st.booleans()):
        lags[PRICE] = draw(st.lists(st.integers(1, 3), min_size=1, unique=True))
    series = {
        PRICE: _frame(0, _DAYS, 0),
        _WEIGHTS: draw(_holed(1)),
        "hydro_sched": draw(_holed(2)),
    }
    reference = _WEIGHTS if draw(st.booleans()) else None
    return _Drawn(series, Resolved("SOME", lags, reference, 1))


@pytest.mark.operation(of=made.matrices)
@given(drawn=_drawn())
def test_a_day_has_its_row_exactly_where_it_lacks_nothing(drawn: _Drawn) -> None:
    """A day is in both matrices exactly where every value it reads is there."""
    found = drawn.made()
    whole = [day for day in drawn.series[PRICE].index if not drawn.lacks(day)]
    assert found.daily.X.index.tolist() == whole
    assert found.hourly.X.index.tolist() == [day for day in whole for _ in range(24)]


def _read(drawn: _Drawn, name: str, lag: int, days: pd.Index) -> np.ndarray:
    """Return the 24 hours of a series at a lag of each day, as they were handed."""
    return drawn.series[name].loc[days - pd.Timedelta(days=lag)].to_numpy()


@pytest.mark.operation(of=made.matrices)
@given(drawn=_drawn())
def test_an_input_of_a_day_is_the_value_its_column_names(drawn: _Drawn) -> None:
    """An input of the daily matrix is of its column's series, lag and hour."""
    X = drawn.made().daily.X
    groups = drawn.groups()
    assert len(X.columns) == 24 * len(groups) + len(DAY_OF_WEEK_COLUMNS)
    for group, (name, lag) in groups.items():
        found = X[hour_columns(group)].to_numpy()
        assert np.array_equal(found, _read(drawn, name, lag, X.index))


@pytest.mark.operation(of=made.matrices)
@given(drawn=_drawn())
def test_an_input_of_an_hour_is_the_value_at_it(drawn: _Drawn) -> None:
    """An input of the hourly matrix is of its row's hour, or the price's 24 hours."""
    from xai_epf.inputs.columns import HOUR

    found = drawn.made()
    X, days = found.hourly.X, found.daily.X.index
    assert X[HOUR].tolist() == list(range(24)) * len(days)
    groups = drawn.groups()
    whole = {group for group, (name, _) in groups.items() if name == PRICE}
    count = sum(24 if group in whole else 1 for group in groups)
    assert len(X.columns) == count + len([HOUR, *DAY_OF_WEEK_COLUMNS])
    for group, (name, lag) in groups.items():
        values = _read(drawn, name, lag, days)
        if group in whole:
            expected = np.repeat(values, 24, axis=0)
            assert np.array_equal(X[hour_columns(group)], expected)
        else:
            assert np.array_equal(X[group], values.ravel())


@pytest.mark.operation(of=made.matrices)
@given(drawn=_drawn())
def test_a_row_says_the_weekday_of_its_delivery(drawn: _Drawn) -> None:
    """Of the seven weekdays a row says one, that of the day delivered."""
    found = drawn.made()
    for X in (found.daily.X, found.hourly.X):
        weekdays = pd.DatetimeIndex(X.index).dayofweek
        assert np.array_equal(X[DAY_OF_WEEK_COLUMNS], np.eye(7)[weekdays])


@pytest.mark.operation(of=made.matrices)
@given(drawn=_drawn())
def test_a_row_predicts_the_price_of_its_own_day_and_hour(drawn: _Drawn) -> None:
    """What a row predicts is, its reference put back, the price of its day and hour."""
    found = drawn.made()
    price = drawn.series[PRICE].loc[found.daily.X.index].to_numpy()
    assert np.array_equal(found.actual, price)
    back = np.zeros((len(price), 1))
    if found.reference is not None:
        assert found.reference.index.equals(found.daily.X.index)
        back = found.reference.to_numpy()[:, np.newaxis]
    assert found.daily.y.to_numpy() + back == pytest.approx(price)
    assert (found.hourly.y.to_numpy().reshape(-1, 24) + back) == pytest.approx(price)


@pytest.mark.operation(of=made.matrices)
@given(drawn=_drawn())
def test_a_day_that_is_dealt_has_its_row(drawn: _Drawn) -> None:
    """A day of the period with no row is deleted, with what it lacks said."""
    found = drawn.made()
    rows = set(found.daily.X.index)
    for each in _PERIOD:
        day = pd.Timestamp(each)
        assert day in rows or each in found.deleted
        if missing := drawn.lacks(day):
            assert sorted(found.deleted[each]) == sorted(missing)


@pytest.mark.operation(of=Matrices.rows)
@given(
    drawn=_drawn(),
    matrix=st.sampled_from(["daily", "hourly"]),
    in_price=st.booleans(),
)
def test_a_benchmark_is_handed_the_price_itself(
    drawn: _Drawn, matrix: str, *, in_price: bool
) -> None:
    """The rows in price have the inputs of the others, and predict the price itself."""
    found = drawn.made()
    held = found.daily if matrix == "daily" else found.hourly
    rows = found.rows("daily" if matrix == "daily" else "hourly", in_price=in_price)
    assert rows.X.equals(held.X)
    assert rows.y.index.equals(held.X.index)
    if in_price:
        price = drawn.series[PRICE].loc[found.daily.X.index]
        assert np.array_equal(rows.y.to_numpy().ravel(), price.to_numpy().ravel())
    else:
        assert np.array_equal(rows.y, held.y)


@pytest.mark.operation(of=made.matrices)
@given(
    set_name=st.sampled_from(["WITH_PRICE", "WITHOUT_PRICE"]),
    name=st.sampled_from(list(SERIES)),
    place=st.integers(1, _DAYS - 1),
)
def test_no_row_reads_what_its_day_alone_can_tell(
    set_name: str, name: str, place: int
) -> None:
    """Of its delivery day on, a row reads the forecasts of that day and no more."""
    from xai_epf.inputs.information_sets import resolved

    information = resolved(set_name)
    series = {one: _frame(0, _DAYS, number) for number, one in enumerate(SERIES)}
    day = _FIRST + pd.Timedelta(days=place)
    before = _Drawn(series, information).made()
    moved = series[name].copy()
    moved.loc[day:] += 5.0
    after = _Drawn(series | {name: moved}, information).made()
    reads = SERIES[name].kind == "forecast"
    for one, other in (
        (before.daily.X, after.daily.X),
        (before.hourly.X, after.hourly.X),
    ):
        assert np.array_equal(one.loc[day], other.loc[day]) == (not reads)
        assert one.loc[: day - pd.Timedelta(days=1)].equals(
            other.loc[: day - pd.Timedelta(days=1)]
        )
    if before.reference is not None and after.reference is not None:
        assert before.reference.loc[day] == after.reference.loc[day]


def _hours(*values: float) -> list[float]:
    """Return the 24 hours of a day, the first `values` and the rest at 0."""
    return [*values, *[0.0] * (24 - len(values))]


@pytest.mark.formula(of=made._references)
def test_the_reference_is_the_day_before_s_price_weighed_by_its_demand() -> None:
    """A day's reference is the mean price of the day before, by that day's demand."""
    days = pd.date_range("2024-03-04", periods=2)
    price = pd.DataFrame(
        [_hours(10, 30), _hours(500, 500)], index=days, columns=HOUR_COLUMNS
    )
    # The demand of the day itself, 7 and 1, would give another.
    demand = pd.DataFrame(
        [_hours(1, 3), _hours(7, 1)], index=days, columns=HOUR_COLUMNS
    )
    found = made._references(price, demand)
    assert found[days[1]] == (10 * 1 + 30 * 3) / (1 + 3)


@pytest.mark.formula(of=made.matrices)
def test_what_is_predicted_is_the_distance_to_the_reference() -> None:
    """With a reference, each hour predicted is its price less the reference."""
    days = pd.date_range("2024-03-04", periods=2)
    price = pd.DataFrame(
        [_hours(10, 30), _hours(40, 12)], index=days, columns=HOUR_COLUMNS
    )
    demand = pd.DataFrame([_hours(1, 3)] * 2, index=days, columns=HOUR_COLUMNS)
    information = Resolved("SOME", {_WEIGHTS: [1]}, _WEIGHTS, 1)
    found = made.matrices({PRICE: price, _WEIGHTS: demand}, information)
    reference = (10 * 1 + 30 * 3) / (1 + 3)
    away = [40 - reference, 12 - reference, 0 - reference]
    assert found.daily.y.to_numpy()[0, :3].tolist() == away
    assert found.hourly.y.to_numpy()[:3].tolist() == away
