"""The seeds at which two families can be compared: those both have."""


def common_seeds(first, second):
    """Return the seeds of both `first` and `second`, each a family's by seed."""
    return sorted(first.keys() & second.keys())
