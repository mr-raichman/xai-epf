"""The tests of the lines of a pass that runs."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.protocol import progress

_LINES = st.text("ab \n", max_size=12)


@pytest.mark.operation(of=progress._cut)
@given(line=_LINES, columns=st.integers(0, 16))
def test_a_line_is_cut_to_one_row_of_the_terminal(line: str, columns: int) -> None:
    """A line never reaches the terminal's last column, and is whole where it fits."""
    cut = progress._cut(line, columns)
    assert "\n" not in cut
    if columns:
        assert len(cut) < columns
    if "\n" not in line and (not columns or len(line) < columns):
        assert cut == line
    else:
        # What fits of it, in a terminal of three columns or fewer.
        end = "..."[: columns - 1] if columns else "..."
        assert cut.endswith(end)
        assert line.startswith(cut.removesuffix(end))
