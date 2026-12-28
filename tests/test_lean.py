"""The tests of how a lean variant is typed."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf import lean


@pytest.mark.operation(of=lean.flag)
@given(number=st.text("0123456789", max_size=3))
def test_what_is_typed_chooses_the_variant_it_was_told_of(number: str) -> None:
    """The number that a variant's flag has typed chooses that variant."""
    variant = lean.variant(number)
    typed = lean.flag(variant).split()
    assert typed[0] == "--lean"
    assert lean.variant(*typed[1:]) == variant
