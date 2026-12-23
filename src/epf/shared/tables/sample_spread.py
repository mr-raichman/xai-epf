"""How the values of a few seeds are spread: their sample standard deviation."""


def sample_spread(values):
    """Return the sample standard deviation of some values, the one dividing by n - 1.

    Of a single value there is none, and it returns NaN without any warning.
    """
    import math

    import numpy as np

    if len(values) < 2:
        return math.nan
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))
