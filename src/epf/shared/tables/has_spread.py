"""Whether some values have a sample spread."""

from collections.abc import Sized


def has_spread(values: Sized) -> bool:
    """Say whether some values have a sample spread, which a single one lacks."""
    return len(values) > 1
