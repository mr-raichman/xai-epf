"""The tests of the Ljung-Box test of the daily errors."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.passes.measures.part_i.forecasts import by_day, forecast
from tests.passes.measures.told import value
from xai_epf.passes.measures.part_i import ljung_box
from xai_epf.passes.measures.table import Row


def _of(errors: dict[int, float]) -> list[Row]:
    """Return the test of an error a day, by the day's place in the period."""
    days = np.datetime64("2019-01-01") + np.array(list(errors))
    table = by_day(list(errors.values()))
    return ljung_box.rows("dnn", {0: forecast(days, 50.0, table)})


# How many days apart the errors of a pair are, at the most.
_LAGS = range(1, 14 + 1)


def _correlations(rows: list[Row]) -> list[float]:
    return [value(rows, "autocorrelation", subject=str(lag)) for lag in _LAGS]


@pytest.mark.formula(of=ljung_box.rows)
def test_the_statistic_is_ljung_and_box_s() -> None:
    """The Q sums the squares of 14 autocorrelations, each over the days less a lag."""
    # 16 days that err by 1 and by -1 in turn: the autocorrelation at the lag k is that
    # of 16 - k products of 1, all of one sign, over 16.
    rows = _of({day: (-1.0) ** day for day in range(16)})
    # Its square over 16 - k is (16 - k) / 16², and the sum of them goes by 16 · 18.
    statistic = (16 + 2) / 16 * sum(16 - lag for lag in _LAGS)
    assert value(rows, "ljung_box_q", seed=None) == pytest.approx(statistic)
    # A chi-square of 14 degrees is above q with the probability of these 7 terms.
    above = math.exp(-statistic / 2) * sum(
        (statistic / 2) ** term / math.factorial(term) for term in range(7)
    )
    assert value(rows, "ljung_box_p", seed=None) == pytest.approx(above)
    assert _correlations(rows) == pytest.approx(
        [(-1) ** lag * (16 - lag) / 16 for lag in _LAGS]
    )


@pytest.mark.formula(of=ljung_box.rows)
def test_a_day_without_an_error_is_of_no_pair() -> None:
    """An absent day leaves its pairs, whose sum is over the pairs left plus the lag."""
    # The same errors about 3, on 18 days without the fifth and the tenth: 16 remain, 8
    # of each sign. At the lag k there are 18 - k pairs, less those of the two days, one
    # with the day k before and one with that k after, counted once where it is both.
    rows = _of({day: 3 + (-1.0) ** day for day in range(18) if day not in (4, 9)})
    pairs = [
        18
        - lag
        - (lag <= 4)
        - (4 + lag < 18)
        - (lag <= 9)
        - (9 + lag < 18)
        + (lag == 9 - 4)
        for lag in _LAGS
    ]
    assert _correlations(rows) == pytest.approx(
        [(-1) ** lag * n / (n + lag) for lag, n in enumerate(pairs, start=1)]
    )
    statistic = (
        16
        * (16 + 2)
        * sum((n / (n + lag)) ** 2 / (16 - lag) for lag, n in enumerate(pairs, start=1))
    )
    assert value(rows, "ljung_box_q", seed=None) == pytest.approx(statistic)
    assert value(rows, "ljung_box_days", seed=None) == 18 - 2


@pytest.mark.formula(of=ljung_box.rows)
def test_an_autocorrelation_is_never_past_1() -> None:
    """An autocorrelation that the absent days take past 1 is told as 1."""
    # Of 16 days, 12 without error and none beside another, two together at 1 and two
    # at -1: at lag 1, (1 + 1) / (2 + 1) over (1 + 1 + 1 + 1) / 16.
    errors = {2 * day: 0.0 for day in range(12)} | {
        30: 1.0,
        31: 1.0,
        40: -1.0,
        41: -1.0,
    }
    unbound = ((1 + 1) / (2 + 1)) / ((1 + 1 + 1 + 1) / 16)
    found = value(_of(errors), "autocorrelation", subject="1")
    assert found == pytest.approx(min(unbound, 1))


@pytest.mark.operation(of=ljung_box._daily_errors)
@given(
    first=st.dictionaries(st.integers(0, 9), st.integers(-9, 9), min_size=1),
    second=st.dictionaries(st.integers(0, 9), st.integers(-9, 9)),
)
def test_a_day_errs_as_the_first_seed_that_tests_it(
    first: dict[int, int], second: dict[int, int]
) -> None:
    """A later seed fills the days no earlier one tests, and moves none of theirs."""
    start = np.datetime64("2019-01-01")
    found = ljung_box._daily_errors(
        [
            forecast(
                start + np.array(list(errors)), 50.0, by_day(list(errors.values()))
            )
            for errors in (first, second)
            if errors
        ]
    )
    tested = second | first
    assert len(found) == max(tested) - min(tested) + 1
    for day, error in enumerate(found, start=min(tested)):
        assert np.array_equal(error, tested.get(day, math.nan), equal_nan=True)
