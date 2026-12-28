"""The tests of what a fit makes of what a family gives it."""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.protocol import fit


@pytest.mark.formula(of=fit._priced)
def test_a_prediction_in_price_is_its_distance_and_the_reference() -> None:
    """What a family predicts as a distance is told in price with its reference."""
    predicted = np.array([-2.5, 4.0], dtype=np.float32)
    found = fit._priced(predicted, np.array([60.1, 70.2]))
    assert found.tolist() == [60.1 - 2.5, 70.2 + 4]


@pytest.mark.formula(of=fit._priced)
def test_a_prediction_without_a_reference_is_the_price_already() -> None:
    """What a family predicts with no reference is the price as it stands."""
    found = fit._priced(np.array([-2.5, 4.0], dtype=np.float32), None)
    assert found.tolist() == [-2.5, 4.0]
    assert found.dtype == np.float64


@pytest.mark.operation(of=fit._by_row)
@given(places=st.sets(st.integers(0, 30), min_size=1, max_size=4))
def test_an_hour_has_the_reference_of_its_own_day(places: set[int]) -> None:
    """Each hour of some days has the reference of the day it is of."""
    days = pd.date_range("2019-01-01", periods=31)
    reference = pd.Series(np.arange(31.0), index=days)
    found = fit._by_row(reference, days[sorted(places)])
    assert found.tolist() == [place for place in sorted(places) for _ in range(24)]


@pytest.mark.operation(of=fit._checked)
@given(
    moved=st.sampled_from([0.0, 1.0, -1.0, math.inf, math.nan]),
    row=st.integers(0, 23),
    in_price=st.booleans(),
    interacting=st.booleans(),
)
def test_an_explanation_is_kept_where_it_gives_back_its_prediction(
    moved: float, row: int, *, in_price: bool, interacting: bool
) -> None:
    """An explanation is refused where it strays, a NaN among it, and only so."""
    from tests.tables import numbered
    from xai_epf import Refusal
    from xai_epf.passes.models.family import Attribution, Interactions
    from xai_epf.units import PRICE_UNITS, TRANSFORMED_UNITS

    values = numbered(24, 2)
    prediction = 5 + values.sum(axis=1)
    prediction[row] += moved
    attribution = Attribution(
        np.array(["price_lag1", "price_lag7"]),
        values,
        PRICE_UNITS if in_price else TRANSFORMED_UNITS,
        values,
        5.0,
        prediction,
        # Each row of them adds up to the contribution of its column.
        interactions=Interactions(np.array([1]), np.diag(values[1])[np.newaxis])
        if interacting
        else None,
    )
    days = pd.date_range("2019-01-01", periods=1)
    try:
        strayed, _ = fit._checked(attribution, 0, days, {"price": [1, 7]})
    except Refusal:
        assert moved != 0
    else:
        assert moved == strayed == 0
