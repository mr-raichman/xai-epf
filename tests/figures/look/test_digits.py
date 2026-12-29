"""The tests of a number as the thesis writes it."""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.figures.look import digits

_MINUS = "\N{MINUS SIGN}"
_WRITTEN = re.compile(rf"{_MINUS}?\d{{1,3}}(\.\d{{3}})*(,\d+)?(e[-{_MINUS}+]?.+)?")
_NUMBERS = st.one_of(
    st.integers(-(10**12), 10**12).map(str),
    st.floats(-1e9, 1e9).map(lambda value: f"{value:.2f}"),
    st.floats(-1e9, 1e9).map(lambda value: f"{value:.2g}"),
    st.integers(0, 10**6).map(lambda value: f"{_MINUS}{value}"),
)


_WORDS = st.one_of(
    st.sampled_from(["", "-", "1.", ".5", "1.2.3", "1e", "gener"]), st.text("aeh.")
)


@pytest.mark.operation(of=digits.catalan)
@given(number=_NUMBERS, word=_WORDS)
def test_a_number_is_the_same_in_the_thesis_s_separators(
    number: str, word: str
) -> None:
    """A number is grouped in threes and still itself, and no other text changes."""
    written = digits.catalan(number)
    assert _WRITTEN.fullmatch(written)
    back = written.replace(".", "").replace(",", ".").replace(_MINUS, "-")
    assert float(back) == float(number.replace(_MINUS, "-"))
    assert digits.catalan(word) == word
