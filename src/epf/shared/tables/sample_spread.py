"""How the values of a few seeds are spread: their sample standard deviation."""


def sample_spread(values):
    """Return the sample standard deviation of some values, the one dividing by n - 1.

    Of values without one, as `has_spread` says, it returns NaN without any warning.
    """
    import math

    import numpy as np

    from epf.shared.tables.has_spread import has_spread

    if not has_spread(values):
        return math.nan
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))
