"""How a table of drawn values is made: rows by columns, a value a cell."""

import numpy as np
from hypothesis import strategies as st

# Whole numbers of a price's size: their sums are exact, so that what only moves or
# adds them is compared to the last digit.
CELLS = st.integers(-1000, 1000)


def tables(
    rows: int, columns: int, cells: st.SearchStrategy[int] = CELLS
) -> st.SearchStrategy[np.ndarray]:
    count = rows * columns
    return st.lists(cells, min_size=count, max_size=count).map(
        lambda drawn: np.array(drawn, dtype=np.float64).reshape(rows, columns)
    )


def numbered(rows: int, columns: int, first: int = 0) -> np.ndarray:
    """Return a table whose every cell differs, so that one moved is seen."""
    return np.arange(first, first + rows * columns, dtype=np.float64).reshape(
        rows, columns
    )
