"""How a measure is told over a family's seeds, and the seeds two families share."""

from collections.abc import Mapping, Sequence, Sized

import numpy as np

from xai_epf.passes.measures.table import Row


def common_seeds(
    first: Mapping[int, object], second: Mapping[int, object]
) -> list[int]:
    return sorted(first.keys() & second.keys())


def has_spread(values: Sized) -> bool:
    """Say whether some values have a sample spread, which a single one lacks."""
    return len(values) > 1


def over_seeds(
    measure: str,
    family: str,
    values: Sequence[float],
    unit: str,
    **keys: str | float | None,
) -> list[Row]:
    """Return the mean and the sample deviation of a measure, `values` those by seed."""
    from xai_epf.passes.measures.table import row

    return [
        row(f"{measure}_mean", family, float(np.mean(values)), unit, **keys),
        row(f"{measure}_std", family, _sample_spread(values), unit, **keys),
    ]


def _sample_spread(values: Sequence[float]) -> float:
    import math

    if not has_spread(values):
        return math.nan
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))
