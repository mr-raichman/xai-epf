"""The tests of whether an explanation gives back what it explains."""

import math
from typing import NamedTuple

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.models.family import Interactions
from xai_epf.passes.protocol import additivity

_DAYS, _COLUMNS = 2, 3
_ROWS = 24 * _DAYS
_MOVED = st.one_of(st.integers(-9, -1), st.integers(1, 9))


class _Terms(NamedTuple):
    """The terms of an explanation that adds up, and what they give."""

    base: np.ndarray
    values: np.ndarray
    prediction: np.ndarray
    interactions: Interactions | None


@st.composite
def _terms(
    draw: st.DrawFn, *, whole: bool, magnitude: st.SearchStrategy[int]
) -> _Terms:
    """Draw terms of whole numbers, of a family of whole days or of one of hours.

    Whole numbers add up to the last digit.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    most = 10 ** draw(magnitude)
    shape = (_DAYS, _COLUMNS, 24) if whole else (_ROWS, _COLUMNS)
    values = rng.integers(-most, most, shape, endpoint=True).astype(float)
    base = rng.integers(-most, most, 24 if whole else (), endpoint=True)
    base = np.asarray(base, dtype=float)
    interactions = None
    if not whole and draw(st.booleans()):
        sample = np.array(sorted(draw(st.sets(st.integers(0, _ROWS - 1), min_size=1))))
        table = rng.integers(-most, most, (len(sample), _COLUMNS, _COLUMNS))
        table = table.astype(float)
        # Each row of them adds up to the contribution of its column.
        table[:, :, 0] = values[sample] - table[:, :, 1:].sum(axis=2)
        interactions = Interactions(sample, table)
    return _Terms(base, values, base + values.sum(axis=1), interactions)


def _moved(table: np.ndarray, at: int, by: float) -> np.ndarray:
    """Return a table with one of its numbers moved."""
    moved = table.copy()
    moved.flat[at % moved.size] += by
    return moved


def _with_one_moved(
    interactions: Interactions | None, at: int, by: float
) -> Interactions | None:
    if interactions is None:
        return None
    return interactions._replace(values=_moved(interactions.values, at, by))


_SMALL = st.integers(0, 3)


@pytest.mark.operation(of=additivity.strayed)
@given(
    terms=st.booleans().flatmap(lambda whole: _terms(whole=whole, magnitude=_SMALL)),
    moved=_MOVED,
    where=st.sampled_from(["prediction", "expected_base", "interactions", "nothing"]),
    row=st.integers(0, _ROWS - 1),
)
def test_an_explanation_strays_by_what_one_of_its_sums_is_off(
    terms: _Terms, moved: int, where: str, row: int
) -> None:
    """An explanation strays exactly by how far the worst of its sums is moved off."""
    prediction, expected = terms.prediction, terms.base
    interactions = terms.interactions
    if where == "prediction":
        prediction = _moved(prediction, row, moved)
    if where == "expected_base":
        expected = _moved(expected, row, moved)
    if where == "interactions":
        interactions = _with_one_moved(interactions, row, moved)
    still = where == "nothing" or (where == "interactions" and interactions is None)
    found = additivity.strayed(
        values=terms.values,
        base=terms.base,
        prediction=prediction,
        expected_base=None if row % 2 and where == "nothing" else expected,
        interactions=interactions,
    )
    assert found == (0 if still else abs(moved))


@pytest.mark.operation(of=additivity.strayed)
@given(
    terms=_terms(whole=False, magnitude=_SMALL),
    where=st.sampled_from(["prediction", "base", "rows"]),
    row=st.integers(0, _ROWS - 1),
)
def test_a_sum_that_is_no_number_is_told_as_none(
    terms: _Terms, where: str, row: int
) -> None:
    """An explanation with a sum that is not a number strays by no number."""
    table = np.full((1, _COLUMNS, _COLUMNS), math.nan)
    prediction = terms.prediction
    found = additivity.strayed(
        values=terms.values,
        base=terms.base,
        prediction=_moved(prediction, row, math.nan)
        if where == "prediction"
        else prediction,
        expected_base=np.asarray(math.nan) if where == "base" else None,
        interactions=Interactions(np.array([0]), table) if where == "rows" else None,
    )
    assert math.isnan(found)


class _File(NamedTuple):
    """The terms of an explanation as a file holds them, and what they must give."""

    base: np.ndarray
    values: np.ndarray
    prediction: np.ndarray
    interactions: Interactions | None
    unit: str

    def beyond(self) -> bool:
        """Say whether the explanation is told not to give back what it explains."""
        distance, margin = additivity.read_back(*self)
        return not distance <= margin


@st.composite
def _files(draw: st.DrawFn, magnitude: st.SearchStrategy[int]) -> _File:
    """Draw the file of an explanation that adds up, its tables in `float32`."""
    from xai_epf.units import PRICE_UNITS, TRANSFORMED_UNITS

    terms = draw(_terms(whole=draw(st.booleans()), magnitude=magnitude))
    interactions = terms.interactions
    # A third of each term, which `float32` rounds.
    return _File(
        terms.base / 3,
        (terms.values / 3).astype(np.float32),
        terms.prediction / 3,
        None
        if interactions is None
        else Interactions(
            interactions.rows, (interactions.values / 3).astype(np.float32)
        ),
        draw(st.sampled_from([PRICE_UNITS, TRANSFORMED_UNITS])),
    )


@pytest.mark.operation(of=additivity.read_back)
@given(file=_files(st.integers(0, 7)))
def test_rounding_alone_takes_no_explanation_past_its_margin(file: _File) -> None:
    """What adds up before it is rounded to `float32` is within its margin after."""
    assert not file.beyond()


_WRONG = st.one_of(st.floats(1, 100), st.floats(-100, -1), st.just(math.nan))


def _spoilt(file: _File, wrong: float, where: str, at: int) -> _File:
    """Return a file with one number of its explanation moved by `wrong`."""
    if where == "interactions" and file.interactions:
        return file._replace(interactions=_with_one_moved(file.interactions, at, wrong))
    return file._replace(values=_moved(file.values, at, wrong))


@pytest.mark.operation(of=additivity.read_back)
@given(
    file=_files(_SMALL),
    wrong=_WRONG,
    where=st.sampled_from(["values", "interactions"]),
    at=st.integers(0, 10_000),
)
def test_a_number_that_is_not_its_own_is_past_the_margin(
    file: _File, wrong: float, where: str, at: int
) -> None:
    """An explanation with one number moved, or not a number, is past its margin."""
    assert _spoilt(file, wrong, where, at).beyond()


@pytest.mark.operation(of=additivity.read_back)
@given(
    file=_files(_SMALL),
    where=st.sampled_from(["values", "interactions"]),
    at=st.integers(0, 10_000),
)
def test_an_infinite_number_is_past_the_margin(
    file: _File, where: str, at: int
) -> None:
    """An explanation with an infinite number is past its margin."""
    with np.errstate(invalid="ignore"):
        assert _spoilt(file, math.inf, where, at).beyond()
