"""What an explanation sums to: its base plus its contributions."""

import numpy as np


def summed(base, values, axis):
    """Return the base plus the contributions summed over `axis`, in `float64`.

    It also returns the sum of their absolute values, which bounds what the rounding to
    `float32` can have moved there.
    """
    base = np.asarray(base, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    return base + values.sum(axis=axis), np.abs(base) + np.abs(values).sum(axis=axis)


def strayed(base, values, axis, explained):
    """Return how far the sum strays, where it does most, from what it explains."""
    total, _ = summed(base, values, axis)
    return np.abs(total - np.asarray(explained)).max()
