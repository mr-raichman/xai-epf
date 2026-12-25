"""A row of the numbers of a pass, and those that tell a measure over its seeds.

A row is a dictionary with the keys that apply to it, of the columns of the files.
"""

from collections.abc import Sequence

import numpy as np

type Row = dict[str, str | float | None]


def row(
    measure: str,
    family: str | None,
    value: float,
    unit: str,
    **keys: str | float | None,
) -> Row:
    """Return the row of a number of a family, `keys` what else says which one it is."""
    return {"measure": measure, "family": family, **keys, "value": value, "unit": unit}


def over_seeds(
    measure: str,
    family: str,
    values: Sequence[float],
    unit: str,
    **keys: str | float | None,
) -> list[Row]:
    """Return the rows of the mean and of the sample deviation of a measure.

    `values` are those of each seed, in order.
    """
    return [
        row(f"{measure}_mean", family, float(np.mean(values)), unit, **keys),
        row(f"{measure}_std", family, _sample_spread(values), unit, **keys),
    ]


def _sample_spread(values: Sequence[float]) -> float:
    """Return the sample standard deviation of some values, the one dividing by n - 1.

    Of values without one, as `has_spread` says, it returns NaN without any warning.
    """
    import math

    from xai_epf.shared.tables.has_spread import has_spread

    if not has_spread(values):
        return math.nan
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))
