"""The tests of the time a command is told to have taken."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.terminal import elapsed


@pytest.mark.operation(of=elapsed._written)
@given(seconds=st.floats(0, 1_000_000))
def test_the_time_told_is_the_seconds_taken(seconds: float) -> None:
    """The hours, minutes and seconds told are the time taken, cut to whole seconds."""
    hours, minutes, rest = elapsed._written(seconds).split(":")
    assert len(minutes) == len(rest) == len("00")
    assert int(minutes) < 60
    assert int(rest) < 60
    told = int(hours) * 3600 + int(minutes) * 60 + int(rest)
    assert told <= seconds < told + 1
