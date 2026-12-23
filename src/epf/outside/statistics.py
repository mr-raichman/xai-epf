"""How a mean of a few values is taken: the standard library's statistics."""

from collections.abc import Sequence


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of the numbers `values`."""
    import statistics

    return statistics.mean(values)
