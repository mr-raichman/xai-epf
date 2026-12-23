"""The attribution of the elastic net's prediction, in the transformed space."""

from typing import NamedTuple

import pandas as pd


class LinearAttribution(NamedTuple):
    """The contributions of each row per column, and the base of its hour.

    And the row's prediction in the same space, `transformed`, which is the one base
    plus contributions must return.
    """

    values: pd.DataFrame
    base: pd.Series
    transformed: pd.Series
