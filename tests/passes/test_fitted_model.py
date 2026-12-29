"""The tests of the file of a fitted model, and of what its explanation must give."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.tables import numbered
from xai_epf.inputs.days import HOURS_PER_DAY
from xai_epf.passes import fitted_model
from xai_epf.passes.fitted_model import Explanation, FittedModel

_NUMBERS = st.floats(allow_nan=False, allow_infinity=False)
_OPTIONAL = st.one_of(st.none(), _NUMBERS)


def _days(first: int, count: int) -> np.ndarray:
    return np.datetime64("2019-01-01", "D") + np.arange(first, first + count)


def _filled(shape: tuple[int, ...], value: float) -> np.ndarray:
    """Return an array whose cells differ, not all of them of `float32`."""
    return numbered(1, int(np.prod(shape))).reshape(shape) + value


@st.composite
def _explanations(draw: st.DrawFn, days: int) -> Explanation:
    """Draw an explanation of the first `days` test days, of either shape."""
    columns, whole = draw(st.integers(1, 3)), draw(st.booleans())
    rows = days if whole else days * HOURS_PER_DAY
    shape = (days, columns, HOURS_PER_DAY) if whole else (rows, columns)
    sample = draw(st.one_of(st.none(), st.sets(st.integers(0, days * 24 - 1))))
    value = draw(st.floats(-0.5, 0.5))
    transformed = draw(st.booleans())
    return Explanation(
        days=_days(20, days),
        columns=np.array([f"column_{number}" for number in range(columns)]),
        groups=np.array(["price_lag1"] * columns),
        inputs=_filled((rows, columns), value),
        unit=draw(st.sampled_from(["EUR/MWh", "espai transformat"])),
        values=_filled(shape, value),
        base=_filled((HOURS_PER_DAY,), value) if whole else np.asarray(value),
        transformed=_filled((days * HOURS_PER_DAY,), value) if transformed else None,
        interaction_rows=None if sample is None else np.array(sorted(sample), int),
        interactions=None
        if sample is None
        else _filled((len(sample), columns, columns), value),
    )


@st.composite
def _models(draw: st.DrawFn) -> FittedModel:
    from tests.tables import tables
    from xai_epf.passes.fitted_model import Forecast

    days = draw(st.integers(1, 3))
    actual = draw(tables(days, HOURS_PER_DAY))
    explained = draw(st.booleans())
    rows = days * HOURS_PER_DAY
    return FittedModel(
        rank=draw(st.integers(0, 9)),
        forecast=Forecast(
            days_training=_days(0, draw(st.integers(0, 3))),
            days_validation=_days(10, draw(st.integers(0, 3))),
            days=_days(20, days),
            predicted=actual + draw(st.floats(-0.5, 0.5)),
            actual=actual,
            training_mae=draw(_OPTIONAL),
            training_mse=draw(_OPTIONAL),
        ),
        scores={"r2": draw(_NUMBERS), "mae": draw(_NUMBERS)},
        strayed=draw(_NUMBERS),
        explanation=draw(_explanations(days)) if explained else None,
        reference=_filled((rows,), 0.1) if draw(st.booleans()) else None,
        kept={"trees": 7},
    )


def _saved(value: object) -> object:
    """Return what the file holds of a value: a table of decimals in `float32`."""
    if isinstance(value, np.ndarray) and value.ndim > 1 and value.dtype.kind == "f":
        return value.astype(np.float32)
    return value


@pytest.mark.operation(of=fitted_model.packed)
@given(model=_models())
def test_a_file_gives_back_the_model_it_was_written_of(model: FittedModel) -> None:
    """A model is read as it was saved, its explanation's tables alone in `float32`."""
    found = fitted_model.unpacked(fitted_model.packed(model))
    np.testing.assert_equal(found.forecast, model.forecast)
    assert found.scores == model.scores
    assert (found.rank, found.strayed) == (model.rank, model.strayed)
    np.testing.assert_equal(found.reference, model.reference)
    explained = model.explanation
    np.testing.assert_equal(
        found.explanation and tuple(found.explanation),
        explained and tuple(map(_saved, explained)),
    )


@pytest.mark.operation(of=Explanation.prediction)
@given(
    test=st.integers(1, 4),
    explained=st.integers(1, 4),
    referred=st.booleans(),
    transformed=st.booleans(),
)
def test_an_explanation_must_give_its_own_rows_less_their_reference(
    test: int, explained: int, *, referred: bool, transformed: bool
) -> None:
    """What an explanation must give is, its reference put back, its rows' forecast."""
    from xai_epf.inputs.units import PRICE_UNITS

    count = min(test, explained)
    predicted = numbered(test, HOURS_PER_DAY)
    reference = np.repeat(np.arange(1.0, test + 1), HOURS_PER_DAY)
    in_its_space = -numbered(count, HOURS_PER_DAY).ravel()
    explained_rows = Explanation(
        days=_days(0, count),
        columns=np.array(["price_lag1"]),
        groups=np.array(["price_lag1"]),
        inputs=numbered(count * HOURS_PER_DAY, 1),
        unit=PRICE_UNITS,
        values=numbered(count * HOURS_PER_DAY, 1),
        base=np.asarray(0.0),
        transformed=in_its_space if transformed else None,
        interaction_rows=None,
        interactions=None,
    )
    found = explained_rows.prediction(
        _days(0, test), predicted, reference if referred else None
    )
    if transformed:
        assert np.array_equal(found, in_its_space)
        return
    for row, value in enumerate(found):
        day, hour = divmod(row, HOURS_PER_DAY)
        put_back = value + (day + 1 if referred else 0)
        assert put_back == predicted[day, hour]
    assert len(found) == count * HOURS_PER_DAY
