"""The tests of what two matrices are told apart by."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.tables import tables
from xai_epf.passes.protocol import fingerprints

type _Tables = list[pd.DataFrame | pd.Series | None]
type _Deleted = dict[dt.date, str | list[str]]

_EDITS = ("nothing", "value", "day", "column", "reference", "reason", "deleted")


def _made(
    values: np.ndarray, edit: str, row: int, column: int
) -> tuple[_Tables, _Deleted]:
    """Return a table, a reference and the deleted days, with one thing edited."""
    values = values.copy()
    places, names = [0, 1, 2], ["price_lag1_h00", "hour"]
    if edit == "value":
        values[row, column] = np.nextafter(values[row, column], np.inf)
    if edit == "day":
        places[row] += 10
    if edit == "column":
        names[column] += "x"
    index = pd.Timestamp("2019-01-01") + pd.to_timedelta(places, unit="D")
    frame = pd.DataFrame(values, index=index, columns=names)
    reference = None if edit == "reference" else frame.iloc[:, 0].rename("reference")
    why = "no_whole_week" if edit == "reason" else "week"
    deleted: _Deleted = {dt.date(2019, 2, 1): ["price_lag1"]}
    if edit != "deleted":
        deleted[dt.date(2019, 2, 2)] = why
    return [frame, reference], deleted


@pytest.mark.operation(of=fingerprints._matrices_bytes)
@given(
    values=tables(3, 2),
    edit=st.sampled_from(_EDITS),
    row=st.integers(0, 2),
    column=st.integers(0, 1),
)
def test_any_edit_of_the_matrices_is_seen(
    values: np.ndarray, edit: str, row: int, column: int
) -> None:
    """Matrices have the same bytes only where no value, name, day or reason moved."""
    one, other = (
        b"".join(fingerprints._matrices_bytes(*_made(values, each, row, column)))
        for each in ("nothing", edit)
    )
    assert (one == other) == (edit == "nothing")
