"""How the values of a few seeds are spread: their sample standard deviation."""


def sample_spread(values):
    """Torna la desviació estàndard mostral d'uns valors, la que divideix per n - 1.

    D'un sol valor no n'hi ha, i torna NaN sense cap avís.
    """
    import math

    import numpy as np

    if len(values) < 2:
        return math.nan
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))
