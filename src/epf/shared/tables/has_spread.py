"""Whether some values have a sample spread."""


def has_spread(values):
    """Say whether some values have a sample spread, which a single one lacks."""
    return len(values) > 1
