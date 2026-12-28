"""The tests of the linear model of each hour."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.columns import DAY_OF_WEEK_COLUMNS, HOUR
from xai_epf.passes.models.elastic_net import regression
from xai_epf.passes.models.family import Rows

_DAYS = 14
_HOURS = st.integers(0, 23)
_SERIES = ("demand_fcst", "solar_fcst")
_COLUMNS = [*_SERIES, *DAY_OF_WEEK_COLUMNS]


class _Drawn(NamedTuple):
    """The training rows of a model, and its penalty and its mixing.

    `still` are the hours at which the solar is the same every day, as at night.
    """

    rows: Rows
    still: set[int]
    penalty: float
    mixing: float

    def fitted(self) -> regression.Hours:
        return regression.fit_rows(
            regression.prepared(self.rows), self.penalty, self.mixing
        )


@st.composite
def _drawn(draw: st.DrawFn) -> _Drawn:
    """Draw the hourly matrix of two series and the weekday, of two weeks.

    The dummies stand before the series, as no model has them. The solar is still at
    some hours, and at others zero on most of the days, as in the evening.
    """
    from xai_epf.passes.models.elastic_net.hyperparameters import MIXINGS

    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    still, evening = draw(st.sets(_HOURS)), draw(st.sets(_HOURS, max_size=3))
    hours = np.tile(np.arange(24), _DAYS)
    days = np.repeat(np.arange(_DAYS), 24)
    solar = rng.uniform(100, 8000, len(hours))
    solar[np.isin(hours, list(evening)) & (days < _DAYS - 4)] = 0.0
    solar[np.isin(hours, list(still))] = 0.0
    index = pd.Timestamp("2019-01-01") + pd.to_timedelta(days, unit="D")
    X = pd.DataFrame(
        np.eye(7)[pd.DatetimeIndex(index).dayofweek],
        index=index,
        columns=DAY_OF_WEEK_COLUMNS,
    ).assign(
        demand_fcst=rng.uniform(20000, 40000, len(hours)), solar_fcst=solar, hour=hours
    )
    y = pd.Series(
        X["demand_fcst"] / 500 - solar / 200 + rng.uniform(-30, 30, len(hours))
    )
    return _Drawn(
        Rows(X, y),
        still,
        draw(st.sampled_from([0.001, 0.01, 0.1])),
        draw(st.sampled_from(MIXINGS)),
    )


def _at(X: pd.DataFrame, hours: set[int]) -> pd.DataFrame:
    """Return the rows of some hours, as many as the model of each was fitted on."""
    return X[X[HOUR].isin(hours)]


@pytest.mark.operation(of=regression.prepared)
@given(drawn=_drawn())
def test_each_column_of_an_hour_weighs_alike_before_the_penalty(drawn: _Drawn) -> None:
    """Each column that moves in an hour has there mean 0 and deviation 1."""
    for number, prepared in enumerate(regression.prepared(drawn.rows)):
        names = prepared.design.columns
        assert sorted(names) == sorted(
            set(_COLUMNS) - ({"solar_fcst"} if number in drawn.still else set())
        )
        assert prepared.matrix.shape == (_DAYS, len(names))
        assert prepared.matrix.mean(axis=0) == pytest.approx(0, abs=1e-9)
        assert prepared.matrix.std(axis=0) == pytest.approx(1)


@pytest.mark.operation(of=regression.fit_rows)
@given(drawn=_drawn(), moved=_HOURS)
def test_an_hour_s_model_is_of_its_own_rows(drawn: _Drawn, moved: int) -> None:
    """A price moved at an hour moves the predictions of that hour alone."""
    X, y = drawn.rows
    at = (X[HOUR] == moved).to_numpy()
    changed = y + np.where(at, 100.0, 0.0)
    before = regression.predict_rows(drawn.fitted(), X).to_numpy()
    again = drawn._replace(rows=Rows(X, changed))
    after = regression.predict_rows(again.fitted(), X).to_numpy()
    assert np.array_equal(before[~at], after[~at])
    assert after[at] == pytest.approx(before[at] + 100)


@pytest.mark.operation(of=regression.predict_rows)
@given(drawn=_drawn(), seed=st.integers(0, 100), count=st.integers(1, 24 * _DAYS))
def test_a_row_is_predicted_the_same_wherever_it_stands(
    drawn: _Drawn, seed: int, count: int
) -> None:
    """A row's prediction is the same in any order and beside any others."""
    model, X = drawn.fitted(), drawn.rows.X
    whole = regression.predict_rows(model, X).to_numpy()
    chosen = np.random.default_rng(seed).permutation(len(X))[:count]
    found = regression.predict_rows(model, X.iloc[chosen]).to_numpy()
    assert found == pytest.approx(whole[chosen])


@pytest.mark.operation(of=regression.attribute_rows)
@given(drawn=_drawn(), hours=st.sets(_HOURS, min_size=1))
def test_the_base_and_the_contributions_are_the_prediction(
    drawn: _Drawn, hours: set[int]
) -> None:
    """The base plus the contributions of a row is what its price is predicted of."""
    model = drawn.fitted()
    X = _at(drawn.rows.X, hours)
    explained = regression.attribute_rows(model, X)
    whole = explained.base + explained.values.sum(axis="columns")
    assert whole.to_numpy() == pytest.approx(explained.transformed.to_numpy())
    price = regression.predict_rows(model, X).to_numpy()
    for number in hours:
        rows = (X[HOUR] == number).to_numpy()
        back = model[number].design.target.back(whole.to_numpy()[rows, np.newaxis])
        assert back.ravel() == pytest.approx(price[rows])


@pytest.mark.operation(of=regression.attribute_rows)
@given(drawn=_drawn(), hours=st.sets(_HOURS, min_size=1))
def test_each_contribution_is_none_on_average_over_the_fitting_rows(
    drawn: _Drawn, hours: set[int]
) -> None:
    """At each hour a column contributes 0 on average to the rows it was fitted on."""
    X = _at(drawn.rows.X, hours)
    explained = regression.attribute_rows(drawn.fitted(), X)
    means = explained.values.groupby(X[HOUR].to_numpy()).mean()
    assert means.to_numpy() == pytest.approx(0, abs=1e-9)


@pytest.mark.operation(of=regression.attribute_rows)
@given(
    drawn=_drawn(),
    at=_HOURS,
    others=st.sets(_HOURS),
    column=st.sampled_from(_COLUMNS),
)
def test_a_column_moved_moves_its_own_contribution_alone(
    drawn: _Drawn, at: int, others: set[int], column: str
) -> None:
    """A column moved at an hour moves no other's contribution, nor its own if still."""
    X, model = _at(drawn.rows.X, {at, *others}), drawn.fitted()
    rows = (X[HOUR] == at).to_numpy()
    shifted = X.copy()
    shifted.loc[rows, column] += 1000.0
    before = regression.attribute_rows(model, X)
    after = regression.attribute_rows(model, shifted)
    moved = after.values - before.values
    assert (moved.drop(columns=column) == 0).all(axis=None)
    assert (moved.loc[~rows, column] == 0).all()
    whole = (after.transformed - before.transformed).to_numpy()
    assert moved[column].to_numpy() == pytest.approx(whole)
    if at in drawn.still and column == "solar_fcst":
        assert (after.values.loc[rows, column] == 0).all()


@pytest.mark.operation(of=regression.largest_penalty)
@given(drawn=_drawn())
def test_the_largest_penalty_is_the_first_that_leaves_no_coefficient(
    drawn: _Drawn,
) -> None:
    """At the largest penalty every coefficient is 0, and at half of it one is not."""
    hours = regression.prepared(drawn.rows)
    largest = regression.largest_penalty(hours, drawn.mixing)
    at, below = (
        max(np.abs(one.line.coefficients).max() for one in model)
        for penalty in (largest, largest / 2)
        for model in [regression.fit_rows(hours, penalty, drawn.mixing)]
    )
    assert at < 1e-12
    assert below > 0


@pytest.mark.formula(of=regression.largest_penalty)
def test_the_largest_penalty_is_the_strongest_product_of_any_hour() -> None:
    """The largest penalty is the most of |X'y| over the rows and the mixing."""
    from tests.passes.models.elastic_net.hours import hour

    # The first hour's target is 2 and -2 about its mean, 12, and its second column 4
    # and -4 about its own, 5; the second hour's, 1 and -1 and 3 and -3.
    hours = (
        hour(np.array([[1.0, 1.0], [-1.0, 9.0]]), np.array([14.0, 10.0])),
        hour(np.array([[3.0], [-3.0]]), np.array([1.0, -1.0])),
    )
    strongest = max(1 * 2 + 1 * 2, 4 * 2 + 4 * 2, 3 * 1 + 3 * 1)
    found = regression.largest_penalty(hours, 0.25)
    assert found == strongest / (2 * 0.25)
