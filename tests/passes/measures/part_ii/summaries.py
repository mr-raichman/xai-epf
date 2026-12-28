"""How what a model says is made of its numbers, for the tests of what reads it."""

from collections.abc import Sequence

import numpy as np

from xai_epf.passes.measures.part_ii.model import Summary


def summary(
    shares: Sequence[float],
    slopes: Sequence[float] = (1.0, 1.0),
    magnitudes: Sequence[float] = (1.0, 2.0, 3.0),
    rows: np.ndarray | None = None,
) -> Summary:
    """Return a summary of the groups `a`, `b` and `c`, the last two of them series."""
    return Summary(
        shares=dict(zip("abc", shares, strict=True)),
        slopes=dict(zip("bc", slopes, strict=True)),
        magnitudes=dict(zip("abc", magnitudes, strict=True)),
        unit="espai transformat",
        rows=rows,
    )
