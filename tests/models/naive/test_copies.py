"""The tests of the day each naive forecast copies."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.inputs.days import HOURS_PER_DAY
from xai_epf.models.family import Fitted, Rows
from xai_epf.models.naive import copies

_FIRST = pd.Timestamp("2019-01-01")
_WEEK = 7
# Days with a price a week before.
_TEST = st.sets(st.integers(_WEEK, 40), min_size=1, max_size=9)
_TUESDAY, _FRIDAY = 1, 4


def _table(places: list[int]) -> pd.DataFrame:
    """Return a price whose every hour differs, of the days at `places`."""
    from tests.tables import numbered
    from xai_epf.inputs.days import HOUR_COLUMNS

    index = _FIRST + pd.to_timedelta(places, unit="D")
    values = numbered(41, HOURS_PER_DAY)[places]
    return pd.DataFrame(values, index=index, columns=HOUR_COLUMNS)


def _copied(copy: Callable[..., Fitted], test: set[int]) -> np.ndarray:
    price, asked = _table(list(range(41))), _table(sorted(test))
    rows = Rows(asked, asked)
    found = copy(rows, rows, asked, asked, price, 0, {}, 0)
    return found.predicted.reshape(-1, HOURS_PER_DAY)


@pytest.mark.operation(of=copies._previous_day)
@given(test=_TEST)
def test_the_copy_of_the_day_is_the_day_before(test: set[int]) -> None:
    """Each hour is forecast as the same one of the day before."""
    before = _table([place - 1 for place in sorted(test)])
    assert np.array_equal(_copied(copies._previous_day, test), before)


@pytest.mark.operation(of=copies._previous_week)
@given(test=_TEST)
def test_the_copy_of_the_week_is_the_same_day_of_the_one_before(test: set[int]) -> None:
    """Each hour is forecast as the same one of a week before."""
    before = _table([place - _WEEK for place in sorted(test)])
    assert np.array_equal(_copied(copies._previous_week, test), before)


@pytest.mark.operation(of=copies._similar_day)
@given(test=_TEST)
def test_the_similar_day_is_the_day_before_from_tuesday_to_friday(
    test: set[int],
) -> None:
    """A day from Tuesday to Friday copies the day before, any other the week before."""
    before = [
        place - (1 if _TUESDAY <= day.dayofweek <= _FRIDAY else _WEEK)
        for place, day in zip(sorted(test), _table(sorted(test)).index, strict=True)
    ]
    assert np.array_equal(_copied(copies._similar_day, test), _table(before))


@pytest.mark.formula(of=copies._previous_week)
def test_the_copy_of_the_week_is_scored_on_the_training_days() -> None:
    """The MAE and the MSE of the weekly copy in training are over its training days."""
    # Each price is that of a week before and 7 days of 24 hours more, but the last
    # training day's first 12 hours, 70 less; no test day counts.
    price = _table(list(range(41)))
    price.iloc[13, :12] -= 70
    training = price.iloc[10:14]
    rows, test = Rows(training, training), price.iloc[[20]]
    found = copies._previous_week(rows, rows, test, test, price, 0, {}, 0)
    step = 7 * 24
    assert found.training_mae == (7 * step + (step - 70)) / 8
    assert found.training_mse == (7 * step**2 + (step - 70) ** 2) / 8
