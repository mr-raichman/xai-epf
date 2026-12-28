"""The tests of the numbers a correlogram shows."""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from xai_epf.passes.figures import correlograms

_NUMBER = re.compile(r"p ([=<]) ([0-9.,e\N{MINUS SIGN}]+)")


@pytest.mark.formula(of=correlograms._correlogram)
def test_white_noise_falls_within_1_96_over_the_root_of_the_days() -> None:
    """The band is of 1.96 over the root of the days with an error, on either side."""
    import math
    from unittest import mock

    import pandas as pd

    from xai_epf.passes.measures.table import row

    told = {"ljung_box_p": 0.03, "ljung_box_days": 400.0, "autocorrelation": 0.1}
    keys = {"other_family": None, "seed": None, "hour": None, "other_subject": None}
    secondary = pd.DataFrame(
        [
            row(measure, "dnn", value, "", rank=0, subject="1", **keys)
            for measure, value in told.items()
        ]
    )
    panel = mock.Mock()
    correlograms._correlogram(panel, secondary, "dnn", 1, (0.0, 0.0, 0.0))
    bound = 1.96 / math.sqrt(400)
    assert panel.band.call_args.args == pytest.approx((-bound, bound))


@pytest.mark.operation(of=correlograms._p_value)
@given(value=st.floats(0, 1))
def test_a_p_value_is_told_to_two_digits_or_as_under_the_smallest(value: float) -> None:
    """A p-value told is itself to two digits, or the limit it is under."""
    match = _NUMBER.fullmatch(correlograms._p_value(value))
    assert match is not None
    told = float(match[2].replace(",", ".").replace("\N{MINUS SIGN}", "-"))
    if match[1] == "<":
        assert value < told
    else:
        assert told == pytest.approx(value, rel=0.05)
