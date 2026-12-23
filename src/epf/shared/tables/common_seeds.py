"""The seeds at which two families can be compared: those both have."""

from collections.abc import Mapping


def common_seeds(
    first: Mapping[int, object], second: Mapping[int, object]
) -> list[int]:
    """Return the seeds of both `first` and `second`, each a family's by seed."""
    return sorted(first.keys() & second.keys())
